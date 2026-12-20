"""DD Monitor CE 1.1.4 function center with an isolated, offline host window."""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("DDM_NO_SAVE", "1")

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QHBoxLayout, QToolButton, QVBoxLayout, QWidget
from ddm.plugins import PluginContext, PluginManager
from ddm.workspace_controls import WorkspaceControls
from plugins.match_sync.plugin import MatchSyncPlugin

APP = QApplication.instance() or QApplication([])
KEY = ("match_sync", "entry")


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        host = self.host = QWidget()
        self.addCleanup(APP.sendPostedEvents, None, QEvent.DeferredDelete)
        self.addCleanup(host.deleteLater)
        host.resize(1280, 800)
        host._content = QWidget(host)
        host._content.setGeometry(200, 0, 1080, 800)
        host.settings = {}
        self.sidebar = side = host.sidebar = QWidget(host)
        side.side = "left"
        side._bar_row_box = None
        side._detach_from_rows = Mock()
        side.presentation_control = SimpleNamespace(orientation=SimpleNamespace(portrait=Mock()))
        rail, holder = QWidget(side), QWidget(side)
        nav = side.navigation = SimpleNamespace(
            rail=rail, top=QVBoxLayout(rail), pin_holder=holder, pin_box=QVBoxLayout(holder),
            divider=QWidget(side), tools_divider=QWidget(side), follow_button=QToolButton(side))
        nav.active_button = nav.follow_button
        nav.buttons = lambda: [nav.follow_button]
        nav.activate = lambda button: setattr(nav, "active_button", button)
        manager = PluginManager(host, plugins_dir=self.temp.name, enabled=[])
        self.context = PluginContext(manager, KEY[0])
        self.plugin = MatchSyncPlugin()
        self.addCleanup(self.plugin.on_unload)
        host.show()

    def test_center_search_pin_open_close_and_unload(self):
        center = self.sidebar.workspace_controls = WorkspaceControls(self.sidebar)
        center.restore_pins([])
        self.plugin.on_load(self.context)
        self.assertIn(KEY, center.entries)
        self.assertEqual(center.entries[KEY][0], 20)
        center.launcher.click()
        row, launch, pin = center._rows[KEY]
        center.search.setText("unrelated")
        self.assertTrue(row.isHidden())
        center.search.setText("比赛二路")
        self.assertFalse(row.isHidden())
        pin.click()
        self.assertIn(KEY, center.pinned())
        launch.click()
        view = self.plugin.viewer
        self.assertTrue(view.isVisible())
        self.assertIs(view.parentWidget(), self.host._content)
        self.assertTrue(self.plugin.entry.isChecked())
        self.plugin.entry.click()
        self.assertFalse(view.isVisible())
        self.plugin.entry.click()
        self.assertTrue(view.isVisible())
        view.reject()
        self.assertFalse(self.plugin.entry.isChecked())
        self.plugin.on_unload()
        self.assertNotIn(KEY, center.entries)
        self.assertNotIn(KEY, center._rows)

    def test_center_does_not_override_old_sidebar_methods(self):
        side = self.sidebar
        side.tool_row = QWidget(side)
        side.layout_button = QToolButton(side)
        side.set_side = original = Mock()
        side.workspace_controls = center = WorkspaceControls(side)
        self.plugin.on_load(self.context)
        self.assertIn(KEY, center.entries)
        self.assertIs(side.set_side, original)
        side.side = "top"
        center.sync_layout()
        side.presentation_control.orientation.portrait.fit_pins.assert_called()

    def test_deferred_layout_does_not_touch_a_destroyed_tile(self):
        self.sidebar.workspace_controls = WorkspaceControls(self.sidebar)
        self.plugin.on_load(self.context)
        self.plugin.entry.click()
        self.plugin.viewer.picture.bottom.resize(500, 55)
        self.plugin.on_unload()
        self.host.deleteLater()
        self.doCleanups()
        with patch("sys.excepthook") as errors:
            APP.processEvents()
            errors.assert_not_called()

    def test_legacy_sidebar_uses_its_own_button(self):
        side = self.sidebar
        side.tool_row = QWidget(side)
        side.layout_button = QToolButton(side)
        QHBoxLayout(side.tool_row).addWidget(side.layout_button)
        self.plugin.on_load(self.context)
        self.assertIs(self.plugin.entry.parentWidget(), side.tool_row)
        self.assertFalse(self.plugin.entry.isHidden())

    def test_no_sidebar_keeps_tile_menu(self):
        self.plugin.on_load(self.context)
        actions = self.plugin.tile_actions(SimpleNamespace(room={"room_id": "11"}))
        self.assertEqual(actions[0][0], "比赛二路同步…")
