"""Offscreen integration checks with DD_Monitor_CE on PYTHONPATH, no live rooms."""
import os
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("DDM_NO_SAVE", "1")

from PySide6.QtCore import QEvent, QRectF
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton, QWidget

from ddm.plugins import PluginManager
from plugins.match_sync import autocrop, media, viewer

APP = QApplication.instance() or QApplication([])
LEFT = (.1, .1, .25, .25)
RIGHT = (.6, .6, .25, .25)


class Viewing(unittest.TestCase):
    def setUp(self):
        self.settings = {}
        self.window = QWidget()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.context = SimpleNamespace(
            window=self.window, manager=PluginManager(self.window, plugins_dir=directory.name, enabled=[]),
            setting=self.settings.get, set_setting=self.settings.__setitem__)
        self.v = viewer.Viewer(self.context, {})
        self.addCleanup(APP.sendPostedEvents, None, QEvent.DeferredDelete)
        self.addCleanup(self.window.deleteLater)
        self.addCleanup(self.v.stop)
        for key in ("11", "22", "33"):
            self.assertTrue(self.v.add_room(key))
        self.v.pip_check.setChecked(True)
        self.source("22")

    def source(self, key):
        self.v.pip_source.setCurrentIndex(self.v.pip_source.findData(key))
        self.assertEqual(self.v.pip_active_room(), key)

    def place(self, rect):
        self.v.canvas.pip_rect = rect
        self.v._pip_geometry_changed(*rect)

    def test_memory_survives_switch_removal_and_restart(self):
        self.place(LEFT)
        self.v.rows["22"].pip_crop = RIGHT
        self.v.track_check.setChecked(True)
        self.source("33")
        self.assertFalse(self.v.track_check.isChecked())
        self.place(RIGHT)
        self.source("22")
        self.assertEqual(self.v.canvas.pip_rect, LEFT)
        self.v.remove_room("22")
        self.assertEqual(self.v.canvas.pip_rect, RIGHT)
        self.v.save()
        other = viewer.Viewer(self.context, {})
        self.addCleanup(other.stop)
        other.add_room("11")
        other.add_room("22")
        self.assertEqual(other.canvas.pip_rect, LEFT)
        self.assertEqual(other.canvas.pip_crop, RIGHT)
        self.assertTrue(other.track_check.isChecked())
        self.assertTrue(other.canvas.pip_waiting)

    def test_old_position_only_migrates_to_original_room(self):
        self.settings["pip"] = {"enabled": True, "room": "33", "rect": list(LEFT)}
        other = viewer.Viewer(self.context, {})
        self.addCleanup(other.stop)
        for key in ("11", "22", "33"):
            other.add_room(key)
        self.assertIsNone(other.rows["22"].pip_rect)
        self.assertEqual(other.rows["33"].pip_rect, LEFT)

    def test_layout_buttons_restore_order_reference_and_manual_offset(self):
        v = self.v
        v.automatic.setChecked(False)
        v.main.setCurrentIndex(v.main.findData("33"))
        self.source("22")
        self.place(LEFT)
        v.rows["22"].delay.setValue(1.5)
        v.rows["22"].volume.setValue(37)
        dialog = viewer.MatchSettingsDialog(v)
        buttons = {b.text(): b for b in dialog.findChildren(QPushButton)}
        buttons["保存布局"].click()
        v.remove_room("33")
        v.automatic.setChecked(True)
        self.place(RIGHT)
        buttons["恢复布局"].click()
        self.assertEqual(list(v.rows), ["11", "22", "33"])
        self.assertEqual(v.main.currentData(), "33")
        self.assertEqual(v.pip_active_room(), "22")
        self.assertEqual(v.canvas.pip_rect, LEFT)
        self.assertEqual(v.rows["22"].volume.value(), 37)
        self.assertEqual(v.rows["22"].delay.value(), 1.5)
        self.assertFalse(v.running)

    def test_bad_layout_and_active_playback_leave_rows_intact(self):
        v = self.v
        v.save_layout()
        orig = dict(v.rows)
        v.running = True
        self.assertIn("停止", v.restore_layout())
        v.running = False
        self.settings["match_layout"]["rooms"][-1]["room_id"] = "missing:123"
        self.assertIn("保留", v.restore_layout())
        self.assertEqual(orig, v.rows)

    def test_tracker_uses_real_qt_signals_and_rejects_stale_results(self):
        v, row = self.v, self.v.rows["22"]
        row.pip_crop = LEFT
        v.track_check.setChecked(True)
        token = v.track_token
        self.source("33")
        self.source("22")
        row.decoder = Mock()
        v.running = True
        v._tracking_finished(token, (RIGHT, 1.))
        self.assertIsNone(v.track_pending)
        image = QImage(160, 90, QImage.Format_RGB32)
        image.fill(0x203040)
        with patch.object(viewer, "camera_available", return_value=True), \
                patch.object(viewer, "detect_auto_crop", return_value=(RIGHT, .9)) as detect:
            for key in range(6):
                v.canvas.set_pip((key, image))
                v.track_next = 0
                v._sample_camera(row)
                deadline = time.monotonic() + 5
                while v.tracking_busy and time.monotonic() < deadline:
                    APP.processEvents()
                    time.sleep(.002)
                self.assertFalse(v.tracking_busy)
                self.assertEqual(row.pip_crop, LEFT if key < 5 else RIGHT)
            self.assertEqual(detect.call_count, 2)
        v.running = False
        with patch.object(v, "_crop_dialog", return_value=LEFT):
            v._pip_crop_clicked()
        self.assertFalse(row.track_camera)

    def _start_camera(self):
        v, row = self.v, self.v.rows["22"]
        v.canvas.image_rect = QRectF(0, 0, 1280, 720)
        v.track_check.click()
        v.running = True
        row.decoder = Mock()
        return row

    def _feed_camera(self, images):
        v = self.v
        for key, image in enumerate(images):
            v.rows["22"].decoder.picture_at.return_value = (key, image)
            v.track_next = 0
            v._render_pip(key, {"22": 0})
        deadline = time.monotonic() + 5
        while v.tracking_busy and time.monotonic() < deadline:
            APP.processEvents()
            time.sleep(.002)
        self.assertFalse(v.tracking_busy)

    def test_one_switch_crops_first_batch_without_a_second_button(self):
        v = self.v
        self.assertNotIn("自动框选", [button.text() for button in v.findChildren(QPushButton)])
        self.assertEqual(v.track_check.text(), "自动框选摄像头")
        row = self._start_camera()
        self.assertTrue(v.canvas.pip_waiting)
        image = QImage(1280, 720, QImage.Format_RGB32)
        image.fill(0x203040)
        with patch.object(viewer, "camera_available", return_value=True), \
                patch.object(viewer, "detect_auto_crop", return_value=(RIGHT, 2/3)) as detect:
            self._feed_camera([image] * 3)
        detect.assert_called_once()
        self.assertEqual(row.pip_crop, RIGHT)
        self.assertFalse(v.canvas.pip_waiting)
        self.assertEqual(v.canvas._pip_source(), (768, 432, 320, 180))
        self.assertFalse(v.canvas.pip_box.isEmpty())

    def test_missing_model_explains_how_to_recover(self):
        self._start_camera()
        image = QImage(320, 180, QImage.Format_RGB32)
        image.fill(0)
        with patch.object(viewer, "camera_available", return_value=False):
            self._feed_camera([image] * 3)
        self.assertIn("手动框选", self.v.pip_hint.text())
        self.assertTrue(self.v.canvas.pip_box.isEmpty())
        self.v.track_check.click()
        self.assertFalse(self.v.canvas.pip_box.isEmpty())

    def test_douyu_alias_and_room_use_the_same_camera_mode(self):
        row = self._start_camera()
        image = QImage(960, 540, QImage.Format_RGB32)
        image.fill(0x203040)
        for key in ("douyu:6657", "douyu:6979222", "6657", "douyu:178432"):
            self.v._reset_tracking()
            with self.subTest(room=key), patch.object(row, "room_id", key), \
                    patch.object(viewer, "camera_available", return_value=True), \
                    patch.object(viewer, "detect_auto_crop", return_value=(None, 0.)) as detect:
                self._feed_camera([image] * 3)
                self.assertEqual(detect.call_args.kwargs["inset_only"],
                                 key in ("douyu:6657", "douyu:6979222"))

    def test_inset_requires_periodic_reacquisition_and_hides_previous_position(self):
        v = self.v
        row = self._start_camera()
        img = QImage(960, 540, QImage.Format_RGB32)
        img.fill(0x203040)
        with patch.object(row, "room_id", "douyu:6979222"), \
                patch.object(viewer, "camera_available", return_value=True), \
                patch.object(viewer, "detect_auto_crop", return_value=(LEFT, 1.)) as detect:
            self._feed_camera([img] * 3)
            self.assertIsNotNone(v.track_anchor)
            v.track_anchor_until = 0.
            detect.return_value = (RIGHT, 1.)
            self._feed_camera([img] * 3)
            self.assertIsNone(detect.call_args.kwargs["anchor"])
            self.assertTrue(v.canvas.pip_waiting)
            self._feed_camera([img] * 3)
            self.assertFalse(v.canvas.pip_waiting)
            self.assertEqual(row.pip_crop, RIGHT)
            v.track_check.click()
            self.assertIsNone(v.track_anchor)

    def test_failed_first_batch_retries_quickly_without_showing_the_full_feed(self):
        self._start_camera()
        self.v._tracking_finished(self.v.track_token, (None, 0))
        self.assertIn("重试", self.v.pip_hint.text())
        self.assertLessEqual(self.v.track_next - time.monotonic(), 1.1)
        self.assertTrue(self.v.canvas.pip_waiting)

    def test_saved_crop_needs_confirmation_after_enabling_and_switching_back(self):
        v = self.v
        v.rows["22"].pip_crop = LEFT
        row = self._start_camera()
        image = QImage(320, 180, QImage.Format_RGB32)
        image.fill(0)
        v.canvas.set_pip((1, image))
        self.assertTrue(v.canvas.pip_box.isEmpty())
        v._tracking_finished(v.track_token, (LEFT, .5))
        self.assertTrue(v.canvas.pip_waiting)
        v._tracking_finished(v.track_token, (LEFT, 2/3))
        self.assertFalse(v.canvas.pip_box.isEmpty())
        v.track_check.click()
        self.assertFalse(v.canvas.pip_box.isEmpty())
        v.track_check.click()
        self.assertTrue(v.canvas.pip_box.isEmpty())
        v._tracking_finished(v.track_token, (LEFT, 1.))
        self.assertFalse(v.canvas.pip_waiting)
        v.running = False
        self.source("33")
        self.source("22")
        self.assertTrue(v.canvas.pip_waiting)
        self.assertEqual(row.pip_crop, LEFT)

    def test_new_stream_hides_old_event_crop_until_new_position_is_stable(self):
        v = self.v
        row = self._start_camera()
        token = v.track_token
        v._tracking_finished(token, (LEFT, 1.))
        self.assertFalse(v.canvas.pip_waiting)
        with patch.object(viewer, "Decoder"), patch.object(v, "_start_chat"):
            v._start_row(row)
        self.assertTrue(v.canvas.pip_waiting)
        v._tracking_finished(token, (LEFT, 1.))
        self.assertTrue(v.canvas.pip_waiting)
        v._tracking_finished(v.track_token, (RIGHT, 1.))
        self.assertTrue(v.canvas.pip_waiting)
        self.assertEqual(row.pip_crop, LEFT)
        v._tracking_finished(v.track_token, (RIGHT, 1.))
        self.assertFalse(v.canvas.pip_waiting)
        self.assertEqual(row.pip_crop, RIGHT)

    def test_brief_miss_keeps_verified_crop_but_repeated_loss_hides_it(self):
        v = self.v
        row = self._start_camera()
        image = QImage(320, 180, QImage.Format_RGB32)
        image.fill(0)
        v.canvas.set_pip((1, image))
        v._tracking_finished(v.track_token, (LEFT, 1.))
        v._tracking_finished(v.track_token, (None, 0))
        self.assertFalse(v.canvas.pip_box.isEmpty())
        self.assertLessEqual(v.track_next - time.monotonic(), 1.1)
        v._tracking_finished(v.track_token, (LEFT, 1.))
        v._tracking_finished(v.track_token, (None, 0))
        self.assertFalse(v.canvas.pip_box.isEmpty())
        v._tracking_finished(v.track_token, (None, 0))
        self.assertTrue(v.canvas.pip_box.isEmpty())
        self.assertLessEqual(v.track_next - time.monotonic(), 1.1)
        self.assertEqual(row.pip_crop, LEFT)
        v._tracking_finished(v.track_token, (LEFT, 1.))
        self.assertFalse(v.canvas.pip_box.isEmpty())

    def test_detector_error_preserves_existing_crop(self):
        self.v.rows["22"].pip_crop = LEFT
        row = self._start_camera()
        image = QImage(320, 180, QImage.Format_RGB32)
        image.fill(0)
        with patch.object(viewer, "camera_available", return_value=True), \
                patch.object(viewer, "detect_auto_crop", side_effect=RuntimeError()):
            self._feed_camera([image] * 3)
        self.assertIn("识别异常", self.v.pip_hint.text())
        self.assertEqual(row.pip_crop, LEFT)

    def test_disabled_tracking_ignores_queued_result(self):
        row = self._start_camera()
        token = self.v.track_token
        self.v.track_check.click()
        self.v._tracking_finished(token, (LEFT, 1))
        self.assertEqual(row.pip_crop, autocrop.FULL)

    def test_tracker_rejects_jitter_missing_or_weak_detections(self):
        for candidate, score in [(None, 0), (LEFT, 1), (RIGHT, .5)]:
            self.assertEqual(autocrop.stable_change(LEFT, RIGHT, candidate, score), (None, None))

    def test_offsets_are_relative_signed_and_clear_on_pause(self):
        row = self.v.rows["22"]
        row.decoder = Mock()
        row.sync_state = "已同步"
        self.v.rows["11"].sync_state = "已同步"
        for shift, expected in [(-.375, "+125 ms"), (0, "-250 ms")]:
            row.show_offset({"11": -.25, "22": shift})
            self.assertIn(expected, row.offset_hint.text())
        row.paused = True
        row.show_offset({"11": -.25, "22": 0})
        self.assertNotIn("ms", row.offset_hint.text())
        row.paused = False
        self.v.rows["11"].sync_state = "准备缓存"
        row.show_offset({"11": -.25, "22": 0})
        self.assertNotIn("ms", row.offset_hint.text())

    def test_eco_mode_changes_budget_refresh_and_analysis(self):
        v = self.v
        dialog = viewer.MatchSettingsDialog(v)
        eco = next(b for b in dialog.findChildren(QCheckBox) if b.text() == "性能模式")
        row = v.rows["22"]
        row.decoder = Mock(fps=60)
        for enabled, mb, interval in [(True, 64, 1000), (False, 128, 500)]:
            eco.click()
            self.assertEqual(v.eco_mode, enabled)
            row.decoder.pictures.configure.assert_called_with(mb * 1024 ** 2, 60, active=True)
            self.assertEqual(v.match_timer.interval(), interval)
            self.assertEqual(v.render_timer.interval() >= 34, enabled)

    def test_manual_reconnect_is_local(self):
        v = self.v
        row = v.rows["22"]
        v.running = True
        with patch.object(v, "_start_row") as start, patch.object(v, "_stop_row") as stop:
            v._reconnect_row(row)
            stop.assert_called_once_with(row)
            start.assert_called_once_with(row)
        self.assertIn("22", v.rematch_rooms)

    def test_picture_reader_evicts_frames_when_eco_mode_starts(self):
        reader = media.PictureReader()
        self.v.rows["22"].decoder = Mock(fps=30, pictures=reader)
        self.v._configure_picture_budget()
        frame = QImage(1920, 1080, QImage.Format_RGB32)
        reader.images = {i: QImage(frame) for i in range(16)}
        self.v.set_eco_mode(True)
        self.assertEqual(list(reader.images), list(range(8, 16)))
        self.v.set_eco_mode(False)
        self.assertEqual(reader.byte_limit, 128 * 1024 ** 2)


class Retry(unittest.TestCase):
    def test_long_outage_caps_wait_and_stop_interrupts_it(self):
        worker = media.Decoder.__new__(media.Decoder)
        worker.cancelled = Mock()
        worker.cancelled.is_set.return_value = False
        worker.cancelled.wait.side_effect = [False] * 11 + [True]
        worker.events = Mock()
        worker._resolve = Mock(side_effect=OSError())
        with patch.object(media.recording, "ffmpeg_path", return_value="ffmpeg"):
            worker._run()
        waits = [call.args[0] for call in worker.cancelled.wait.call_args_list]
        self.assertEqual(waits[-3:], [5., 5., 5.])
        self.assertEqual(worker._resolve.call_count, 12)

    def test_resolution_failure_eof_sustained_recovery_and_stop(self):
        worker = media.Decoder.__new__(media.Decoder)
        worker.cancelled = Mock()
        worker.cancelled.is_set.return_value = False
        worker.cancelled.wait.side_effect = [False, False, True]
        worker.events = Mock()
        worker.playback_timestamp = None
        worker.last_frame_received = 0
        worker.history = Mock()
        worker._history = Mock(side_effect=Mock)
        worker._resolve = Mock(side_effect=[OSError(), ("video", {}), ("video", {})])

        def capture(*args):
            if worker._capture.call_count == 2:
                worker.last_frame_received = time.monotonic() + 16

        worker._capture = Mock(side_effect=capture)
        with patch.object(media.recording, "ffmpeg_path", return_value="ffmpeg"):
            worker._run()
        self.assertEqual([c.args[0] for c in worker._resolve.call_args_list], [0, 1, 2])
        self.assertEqual([c.args[0] for c in worker.cancelled.wait.call_args_list], [.5, 1., .5])
        self.assertEqual(worker.events.reset.emit.call_count, 2)
