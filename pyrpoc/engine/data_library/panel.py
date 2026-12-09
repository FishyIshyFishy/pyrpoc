"""The Data Library panel: every open recording and its outputs, under its Experiment."""

# Size is shown against the library's limit because a program output keeps every frame, so a long
# continuous run is what can exhaust a machine.

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QPoint, Qt, QUrl
from PyQt6.QtGui import QAction, QDesktopServices, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QStyle,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from pyrpoc.core.panels import Panel
from pyrpoc.core.program_output import ProgramOutput
from pyrpoc.core.recording import Recording
from pyrpoc.utils.widgets.empty_backdrop import EmptyBackdrop
from pyrpoc.utils.widgets.table import tree_header, viewport_of

from .details import DetailsDialog
from .grouping import (
    ExperimentNode,
    SortBy,
    build_tree,
    program_display_name,
    recording_title,
    sort_tree,
)
from .model import LibraryModel

NAME, PROGRAM, TAKEN, SIZE = range(4)
COLUMNS = ["Name", "Program", "Taken", "Size"]
# The columns that sort, and the order a first click on each gives.
SORTS = {NAME: (SortBy.NAME, False), TAKEN: (SortBy.DATE, True)}
NODE_ROLE = Qt.ItemDataRole.UserRole

# 1024-based, to match the number a task manager shows.
UNITS = ("B", "KB", "MB", "GB", "TB")

Node = ExperimentNode | Recording | ProgramOutput


def format_size(nbytes: int) -> str:
    """Bytes in at most three significant figures, for a narrow column."""
    if nbytes <= 0:
        return "-"
    size = float(nbytes)
    unit = 0
    while size >= 1024.0 and unit < len(UNITS) - 1:
        size /= 1024.0
        unit += 1
    if unit == 0:
        return f"{int(size)} B"
    return f"{size:.1f} {UNITS[unit]}" if size < 10.0 else f"{size:.0f} {UNITS[unit]}"


def taken(iso: str) -> str:
    """When a run started, in local time, to the minute."""
    return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")


def total_bytes(node: Node) -> int:
    if isinstance(node, ExperimentNode):
        return sum(recording.nbytes for recording in node.recordings)
    return node.nbytes


class DataLibraryPanel(Panel):
    display_name = "Data Library"

    def __init__(self, library: LibraryModel, save_folder: Callable[[], Path | None]):
        """``save_folder`` is where Open… and Save start: the current save folder, if one is set."""
        super().__init__()
        self.library = library
        self.save_folder = save_folder
        # What each row shows, so a click maps back to it.
        # Each row holds its index in here.
        self.nodes: list[Node] = []
        self.output_items: dict[ProgramOutput, QTreeWidgetItem] = {}
        # Rows the user folded or unfolded away from the default, by key, kept across rebuilds.
        # Experiments start open and recordings folded, like folders of files.
        self.toggled: set[str] = set()
        self.sort_by, self.descending = SortBy.DATE, True

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 4, 8, 8)
        root.setSpacing(6)
        self.empty = EmptyBackdrop("No data yet", "empty_library", self)
        root.addWidget(self.empty, 1)
        root.addWidget(self.build_tree_view(), 1)
        root.addLayout(self.build_actions_row())

        self.library.subscribe(self.rebuild)
        self.library.auto_purge_changed.connect(self.auto_purge_check.setChecked)
        self.library.load_failed.connect(self.show_load_error)
        self.library.output_changed.connect(self.on_output_changed)
        self.rebuild()

    def build_tree_view(self) -> QTreeWidget:
        self.tree = QTreeWidget(self)
        self.tree.setHeaderLabels(COLUMNS)
        # Click, Ctrl+click, Shift+click and Ctrl+A select as in a file explorer.
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        header = tree_header(self.tree)
        header.setStretchLastSection(False)
        header.setSectionResizeMode(NAME, QHeaderView.ResizeMode.Stretch)
        for column in (PROGRAM, TAKEN, SIZE):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionsClickable(True)
        header.setSortIndicatorShown(True)
        header.sectionClicked.connect(self.on_header_clicked)
        self.show_sort_indicator()

        self.tree.itemSelectionChanged.connect(self.refresh_actions)
        self.tree.itemCollapsed.connect(lambda item: self.set_folded(item, True))
        self.tree.itemExpanded.connect(lambda item: self.set_folded(item, False))
        self.tree.itemDoubleClicked.connect(lambda item, _column: self.open_details(item))
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.show_row_menu)
        self.delete_action = QAction("Delete", self.tree)
        self.delete_action.setShortcut(QKeySequence.StandardKey.Delete)
        self.delete_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.delete_action.triggered.connect(self.delete_selected)
        self.tree.addAction(self.delete_action)
        return self.tree

    def build_actions_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.total_label = QLabel("", self)
        self.total_label.setToolTip("Memory held by every open entry, against the library's limit.")
        row.addWidget(self.total_label)
        self.auto_purge_check = QCheckBox("Auto-purge oldest", self)
        self.auto_purge_check.setToolTip(
            "Over the limit, close the oldest finished entries until back under it. "
            "Entries still recording and masks you drew are never closed."
        )
        self.auto_purge_check.setChecked(self.library.auto_purge)
        self.auto_purge_check.toggled.connect(self.library.set_auto_purge)
        row.addWidget(self.auto_purge_check)
        row.addStretch(1)
        open_btn = QPushButton("Open…", self)
        open_menu = QMenu(open_btn)
        open_menu.addAction("Folder…", self.choose_experiment)
        open_menu.addAction("Recording…", self.choose_recording)
        open_btn.setMenu(open_menu)
        open_btn.setToolTip("Load every recording in a folder, or one recording by its _meta.json.")
        row.addWidget(open_btn)
        self.delete_btn = QPushButton("Delete", self)
        self.delete_btn.setToolTip(
            "Remove the selected entries from the library. Files already saved stay on disk."
        )
        self.delete_btn.clicked.connect(self.delete_selected)
        row.addWidget(self.delete_btn)
        return row

    def rebuild(self) -> None:
        """Redraw the tree, keeping the selection and folding where the rows survive."""
        # Membership changes are rare enough for a full rebuild.
        chosen = {node_key(node) for node in self.selected_nodes()}
        self.tree.clear()
        self.nodes.clear()
        self.output_items.clear()
        experiments = sort_tree(
            build_tree(self.library.recordings(), self.library.folders),
            self.sort_by,
            self.descending,
        )
        for experiment in experiments:
            self.add_experiment(experiment)
        for item in self.items():
            node = self.node_of(item)
            if node is not None and node_key(node) in chosen:
                item.setSelected(True)
        has_rows = bool(experiments)
        self.tree.setVisible(has_rows)
        self.empty.setVisible(not has_rows)
        self.refresh_actions()

    def add_experiment(self, experiment: ExperimentNode) -> None:
        item = QTreeWidgetItem(self.tree, [experiment.label, "", "", ""])
        style = self.style()
        if style is not None:
            icon = QStyle.StandardPixmap.SP_DirIcon
            if experiment.folder is None:
                icon = QStyle.StandardPixmap.SP_FileDialogDetailedView
            item.setIcon(NAME, style.standardIcon(icon))
        font = item.font(NAME)
        font.setBold(True)
        item.setFont(NAME, font)
        item.setToolTip(
            NAME,
            "Runs not saved to disk" if experiment.folder is None else str(experiment.folder),
        )
        item.setText(TAKEN, taken(experiment.latest) if experiment.latest else "")
        self.attach(item, experiment)
        if not experiment.recordings:
            placeholder = QTreeWidgetItem(item, ["No recordings in this folder yet"])
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            font = placeholder.font(NAME)
            font.setItalic(True)
            placeholder.setFont(NAME, font)
        for recording in experiment.recordings:
            self.add_recording(item, recording)
        self.set_size(item, total_bytes(experiment))
        item.setExpanded(experiment.key not in self.toggled)

    def add_recording(self, parent: QTreeWidgetItem, recording: Recording) -> None:
        item = QTreeWidgetItem(
            parent,
            [
                recording_title(recording),
                program_display_name(recording.program_key),
                taken(recording.started_at),
            ],
        )
        where = str(recording.location) if recording.location is not None else "Not saved"
        note = recording.note
        item.setToolTip(NAME, f"{where}\n\n{note}" if note else where)
        self.attach(item, recording)
        for program_output in recording.outputs.values():
            child = QTreeWidgetItem(item, [program_output.name, program_output.type_key])
            self.attach(child, program_output)
            self.output_items[program_output] = child
            self.set_size(child, program_output.nbytes)
        self.set_size(item, total_bytes(recording))
        item.setExpanded(node_key(recording) in self.toggled)

    def attach(self, item: QTreeWidgetItem, node: Node) -> None:
        item.setData(NAME, NODE_ROLE, len(self.nodes))
        self.nodes.append(node)

    def node_of(self, item: QTreeWidgetItem) -> Node | None:
        """What a row shows; None for a placeholder row."""
        index = item.data(NAME, NODE_ROLE)
        return None if index is None else self.nodes[index]

    def items(self) -> list[QTreeWidgetItem]:
        """Every row, depth first."""
        found: list[QTreeWidgetItem] = []
        pending = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while pending:
            item = pending.pop(0)
            if item is not None:
                found.append(item)
                pending.extend(item.child(i) for i in range(item.childCount()))
        return found

    def set_size(self, item: QTreeWidgetItem, nbytes: int) -> None:
        item.setText(SIZE, format_size(nbytes))
        item.setTextAlignment(SIZE, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

    def set_folded(self, item: QTreeWidgetItem, folded: bool) -> None:
        node = self.node_of(item)
        if node is None or isinstance(node, ProgramOutput):
            return
        if folded != isinstance(node, Recording):
            self.toggled.add(node_key(node))
        else:
            self.toggled.discard(node_key(node))

    def on_header_clicked(self, column: int) -> None:
        """Sort by name or by date; a second click on the same column reverses it."""
        if column in SORTS:
            by, first_descending = SORTS[column]
            self.descending = not self.descending if by is self.sort_by else first_descending
            self.sort_by = by
            self.rebuild()
        self.show_sort_indicator()

    def show_sort_indicator(self) -> None:
        column = next(col for col, (by, _) in SORTS.items() if by is self.sort_by)
        order = Qt.SortOrder.DescendingOrder if self.descending else Qt.SortOrder.AscendingOrder
        tree_header(self.tree).setSortIndicator(column, order)

    def on_output_changed(self, program_output: ProgramOutput) -> None:
        """Update one row's size and the total, not the whole tree: a running acquisition
        appends several times a second, and a rebuild would flicker."""
        item = self.output_items.get(program_output)
        if item is None:
            return
        self.set_size(item, program_output.nbytes)
        parent = item.parent()
        while parent is not None:
            node = self.node_of(parent)
            if node is not None:
                self.set_size(parent, total_bytes(node))
            parent = parent.parent()
        self.refresh_total()

    def refresh_total(self) -> None:
        library = self.library
        self.total_label.setText(
            f"{format_size(library.nbytes)} of {format_size(library.limit_bytes)}"
        )
        # The accent, so the warning follows the theme like everything else.
        warning = "color: palette(highlight); font-weight: bold;"
        self.total_label.setStyleSheet(warning if library.over_limit else "color: palette(mid);")

    def selected_nodes(self) -> list[Node]:
        """What the selected rows show, top to bottom."""
        return [
            node
            for item in self.items()
            if item.isSelected() and (node := self.node_of(item)) is not None
        ]

    def delete_selected(self) -> None:
        """Remove every selected row from the library, asking first when that would lose
        recordings never saved to disk."""
        nodes = self.selected_nodes()
        folders = [
            node.folder
            for node in nodes
            if isinstance(node, ExperimentNode) and node.folder is not None
        ]
        # A recording in a selected folder goes with the folder; one selected twice, once.
        recordings = [
            recording
            for recording in dict.fromkeys(each for node in nodes for each in recordings_of(node))
            if recording.folder not in folders
        ]
        unsaved = [recording for recording in recordings if recording.location is None]
        if unsaved and not self.confirm_losing(len(unsaved)):
            return
        self.library.close_many(recordings, folders)

    def confirm_losing(self, count: int) -> bool:
        noun = "recording was" if count == 1 else f"{count} recordings were"
        answer = QMessageBox.question(
            self,
            "Delete Unsaved Data",
            f"{'This' if count == 1 else 'These'} {noun} never saved to disk and will be "
            "lost. Delete anyway?",
        )
        return answer == QMessageBox.StandardButton.Yes

    def show_row_menu(self, position: QPoint) -> None:
        """The selection's menu. Right-clicking a row outside the selection selects that row
        alone first, which the tree does on the press, as a file explorer does."""
        item = self.tree.itemAt(position)
        if item is None or self.node_of(item) is None or not item.isSelected():
            return
        nodes = self.selected_nodes()
        menu = QMenu(self)
        if len(nodes) == 1:
            self.add_single_row_actions(menu, item, nodes[0])
            menu.addSeparator()
        menu.addAction(self.delete_action)
        menu.exec(viewport_of(self.tree).mapToGlobal(position))

    def add_single_row_actions(self, menu: QMenu, item: QTreeWidgetItem, node: Node) -> None:
        if not isinstance(node, ExperimentNode):
            menu.addAction("Details…", lambda: self.open_details(item))
        folder = folder_of(node)
        if folder is None:
            menu.addAction(self.save_action(node, menu))
        else:
            menu.addAction("Show in folder", lambda: self.show_in_folder(folder))

    def open_details(self, item: QTreeWidgetItem) -> None:
        node = self.node_of(item)
        if node is None or isinstance(node, ExperimentNode):
            return
        recording = node if isinstance(node, Recording) else node.recording
        dialog = DetailsDialog(recording, lambda note: self.library.set_note(recording, note), self)
        if dialog.exec():
            # The note shows in the recording's tooltip.
            self.rebuild()

    def save_action(self, node: Node, menu: QMenu) -> QAction:
        """Save a recording that was not saved, or every one of them, once its run has ended."""
        if isinstance(node, ExperimentNode):
            action = QAction("Save all to folder…", menu)
            action.setEnabled(any(recording.finished for recording in node.recordings))
            action.triggered.connect(lambda: self.save_all(node.recordings))
            return action
        recording = node if isinstance(node, Recording) else node.recording
        action = QAction("Save as…", menu)
        action.setEnabled(recording.finished)
        action.triggered.connect(lambda: self.save_as(recording))
        return action

    def save_as(self, recording: Recording) -> None:
        start = Path(self.start_folder()) / default_name(recording)
        path, _ = QFileDialog.getSaveFileName(self, "Save recording as", str(start))
        if path:
            self.report_save_errors([self.library.save(recording, Path(path))])

    def save_all(self, recordings: list[Recording]) -> None:
        """Save every finished recording into one folder, each under its own name."""
        folder = QFileDialog.getExistingDirectory(self, "Save all to folder", self.start_folder())
        if not folder:
            return
        self.report_save_errors(
            [
                self.library.save(recording, Path(folder) / default_name(recording))
                for recording in recordings
                if recording.finished
            ]
        )

    def report_save_errors(self, errors: list[str | None]) -> None:
        problems = [error for error in errors if error is not None]
        if problems:
            QMessageBox.warning(self, "Could Not Save Recording", "\n\n".join(problems))

    def show_in_folder(self, folder: Path) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def start_folder(self) -> str:
        folder = self.save_folder()
        return str(folder) if folder is not None else ""

    def choose_recording(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open recording", self.start_folder(), "pyrpoc recordings (*_meta.json)"
        )
        if path:
            self.library.load(Path(path))

    def choose_experiment(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open folder", self.start_folder())
        if folder:
            self.library.load_experiment(Path(folder))

    def show_load_error(self, message: str) -> None:
        QMessageBox.warning(self, "Could Not Open Recording", message)

    def refresh_actions(self) -> None:
        """An empty panel shows the backdrop and what can fill it, with no Delete
        button to grey out."""
        has_rows = bool(self.nodes)
        self.refresh_total()
        self.total_label.setVisible(has_rows)
        self.delete_btn.setVisible(has_rows)
        has_selection = bool(self.selected_nodes())
        self.delete_btn.setEnabled(has_selection)
        self.delete_action.setEnabled(has_selection)


def node_key(node: Node) -> str:
    """What names a row across rebuilds: its folder, or the open object itself."""
    # An open recording or output is the same object for as long as it is open.
    return node.key if isinstance(node, ExperimentNode) else str(id(node))


def folder_of(node: Node) -> Path | None:
    """The Experiment folder a row's files sit in, if they are on disk."""
    if isinstance(node, ExperimentNode):
        return node.folder
    return node.folder if isinstance(node, Recording) else node.recording.folder


def default_name(recording: Recording) -> str:
    """What a recording is saved as unless renamed: its run's name, or its program's."""
    return recording.name or recording.program_key


def recordings_of(node: Node) -> list[Recording]:
    """The recordings a row stands for: a group's, its own, or its output's."""
    if isinstance(node, ExperimentNode):
        return node.recordings
    return [node if isinstance(node, Recording) else node.recording]
