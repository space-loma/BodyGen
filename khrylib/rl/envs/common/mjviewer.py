"""
Viewer for MuJoCo 3.x
Uses the official mujoco.viewer module with custom extensions.
"""
import mujoco
import glfw
from threading import Lock
import time
import copy
import numpy as np
import imageio


class MjViewerBasic:
    """
    A simple display GUI showing the scene of a simulation with a mouse-movable camera.
    Uses MuJoCo 3.x native viewer functionality.
    """

    def __init__(self, model, data):
        self.model = model
        self.data = data
        self._gui_lock = Lock()
        self._button_left_pressed = False
        self._button_right_pressed = False
        self._last_mouse_x = 0
        self._last_mouse_y = 0

        # Create offscreen renderer for rendering
        self._renderer = None
        self._run_speed = 1.0
        self._paused = False

    def render(self):
        """Render the current simulation state."""
        if self._renderer is None:
            return
        with self._gui_lock:
            self._renderer.update_scene(self.data)
            self._renderer.render()


class MjViewer(MjViewerBasic):
    """
    Extends MjViewerBasic to add video recording and interactive controls.
    Uses mujoco.viewer.launch_passive for the main window.
    """

    def __init__(self, model, data, use_passive=True):
        super().__init__(model, data)

        self._paused = False
        self._advance_by_one_step = False

        # Video recording vars
        self._record_video = False
        self._video_queue = None
        self._video_idx = 0
        self._video_path = "/tmp/video_%07d.mp4"

        # Screen capture vars
        self._image_idx = 0
        self._image_path = "/tmp/frame_%07d.png"

        self._run_speed = 1.0
        self._loop_count = 0
        self._render_every_frame = False

        self._show_mocap = True
        self._transparent = False

        self._time_per_render = 1 / 60.0
        self._hide_overlay = False
        self._user_overlay = {}

        self.video_fps = 30
        self.frame_skip = 1
        self.sim_time = 0
        self.custom_key_callback = None

        # Use MuJoCo 3.x built-in viewer
        self._passive_viewer = None
        self._offscreen_renderer = None
        self._use_passive = use_passive

        # For screenshot compatibility
        self.window = None

    def _init_passive_viewer(self):
        """Initialize the interactive MuJoCo 3.x viewer"""
        if self._passive_viewer is None:
            self._passive_viewer = mujoco.viewer.launch_passive(
                self.model,
                self.data,
                show_left_ui=True,
                show_right_ui=True
            )
            # Get window handle from the viewer
            self.window = getattr(self._passive_viewer, 'window', None)

    def _init_offscreen_renderer(self):
        """Initialize offscreen renderer"""
        if self._offscreen_renderer is None:
            self._offscreen_renderer = mujoco.Renderer(self.model, 800, 600)

    def render(self, width=None, height=None):
        """Render the current simulation state."""
        if self._use_passive:
            # Use interactive viewer
            self._init_passive_viewer()
            if not self._paused:
                self._passive_viewer.render()
        else:
            # Use offscreen rendering
            self._init_offscreen_renderer()

            # For rendering to array (offscreen)
            if width is not None and height is not None:
                self._offscreen_renderer.update_scene(self.data)
                self._offscreen_renderer.render(width, height)
                return

            self._offscreen_renderer.update_scene(self.data)
            self._offscreen_renderer.render()

    def read_pixels(self, width, height, depth=False):
        """Read pixels from the rendering context."""
        self._init_offscreen_renderer()
        self._offscreen_renderer.update_scene(self.data)
        self._offscreen_renderer.render(width, height)
        return self._offscreen_renderer.read_pixels(width, height, depth=depth)

    def setup_camera(self, camera_id, width, height):
        """Setup camera for rendering."""
        self._init_offscreen_renderer()
        self._offscreen_renderer.update_scene(self.data)

    @property
    def cam(self):
        """Return camera object for manipulation."""
        if self._use_passive and self._passive_viewer is not None:
            return self._passive_viewer.cam
        elif self._offscreen_renderer is not None:
            return self._offscreen_renderer.scn.camera
        return None

    def is_running(self):
        """Check if viewer is still running."""
        return self._passive_viewer is not None and self._passive_viewer.is_running()

    def close(self):
        """Close the viewer."""
        if self._passive_viewer is not None:
            self._passive_viewer.close()
            self._passive_viewer = None
            self.window = None


class MjViewerPassive:
    """
    Interactive viewer using MuJoCo 3.x's passive viewer functionality.
    This provides a full-featured window with keyboard/mouse controls.
    """

    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.viewer = None
        self._loop_count = 0
        self._paused = False
        self._run_speed = 1.0
        self._time_per_render = 1 / 60.0
        self.video_fps = 30
        self.frame_skip = 1
        self.custom_key_callback = None

    def render(self):
        """Render frame (called in main loop)."""
        if self.viewer is not None:
            self.viewer.render()

    def setup(self):
        """Launch the interactive viewer."""
        self.viewer = mujoco.viewer.launch_passive(
            self.model,
            self.data,
            show_left_ui=True,
            show_right_ui=True
        )
        return self.viewer

    def is_running(self):
        """Check if viewer is still running."""
        return self.viewer is not None and self.viewer.is_running()

    def close(self):
        """Close the viewer."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


def launch_passive(model, data, key_callback=None):
    """
    Launch a passive MuJoCo viewer with custom key handling.

    Args:
        model: MuJoCo model
        data: MuJoCo data
        key_callback: Optional callback for key events

    Returns:
        mujoco.viewer.Handle object
    """
    viewer = mujoco.viewer.launch_passive(model, data)

    if key_callback is not None:
        # Install custom key callback
        pass

    return viewer


def save_video(queue, filename, fps):
    """Save video from queue to file."""
    writer = imageio.get_writer(filename, fps=fps)
    while True:
        frame = queue.get()
        if frame is None:
            break
        writer.append_data(frame)
    writer.close()
