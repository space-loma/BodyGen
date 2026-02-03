from collections import OrderedDict
import os

from gymnasium import error, spaces
from gymnasium.utils import seeding
import numpy as np
from os import path
from pathlib import Path
import gymnasium as gym

try:
    import mujoco
except ImportError as e:
    raise error.DependencyNotInstalled("{}. (HINT: you need to install mujoco>=3.0.0)".format(e))

DEFAULT_SIZE = 500

from khrylib.rl.envs.common.mjviewer import MjViewer, MjViewerPassive


def convert_observation_to_space(observation):
    if isinstance(observation, list):
        return None

    if isinstance(observation, dict):
        space = spaces.Dict(OrderedDict([
            (key, convert_observation_to_space(value))
            for key, value in observation.items()
        ]))
    elif isinstance(observation, np.ndarray):
        low = np.full(observation.shape, -float('inf'), dtype=np.float32)
        high = np.full(observation.shape, float('inf'), dtype=np.float32)
        space = spaces.Box(low, high, dtype=observation.dtype)
    else:
        raise NotImplementedError(type(observation), observation)

    return space


class MujocoEnv(gym.Env):
    """Superclass for all MuJoCo environments.
    Adapted for MuJoCo 3.x
    """

    def __init__(self, fullpath, frame_skip, mujoco_xml=None):

        if mujoco_xml is not None:
            self.model = mujoco.MjModel.from_xml_string(mujoco_xml)
        else:
            if not path.exists(fullpath):
                # try the default assets path
                fullpath = path.join(Path(__file__).parent.parent.parent.parent, 'assets/mujoco_models', path.basename(fullpath))
                if not path.exists(fullpath):
                    raise IOError("File %s does not exist" % fullpath)
            self.model = mujoco.MjModel.from_xml_path(fullpath)
        self.frame_skip = frame_skip
        self.data = mujoco.MjData(self.model)
        self.viewer = None
        self._viewers = {}

        self.metadata = {
            'render.modes': ['human', 'rgb_array', 'depth_array'],
            'video.frames_per_second': int(np.round(1.0 / self.dt))
        }

        self.init_qpos = self.data.qpos.ravel().copy()
        self.init_qvel = self.data.qvel.ravel().copy()
        self.is_inited = False

        self._set_action_space()

        action = self.action_space.sample()
        observation, _reward, termination, truncation, _info = self.step(action)
        done = (termination or truncation)
        assert not done

        self._set_observation_space(observation)

        self.seed()
        self.is_inited = True

    def _set_action_space(self):
        bounds = self.model.actuator_ctrlrange.copy().astype(np.float32)
        low, high = bounds.T
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        return self.action_space

    def _set_observation_space(self, observation):
        self.observation_space = convert_observation_to_space(observation)
        return self.observation_space

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def reload_sim_model(self, xml_str):
        del self.model
        del self.data
        del self.viewer
        del self._viewers
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)
        self.init_qpos = self.data.qpos.copy()
        self.init_qvel = self.data.qvel.copy()
        self.viewer = None
        self._viewers = {}

    # methods to override:
    # ----------------------------

    def reset_model(self):
        """
        Reset the robot degrees of freedom (qpos and qvel).
        Implement this in each subclass.
        """
        raise NotImplementedError

    def viewer_setup(self):
        """
        This method is called when the viewer is initialized.
        Optionally implement this method, if you need to tinker with camera position
        and so forth.
        """
        pass

    # -----------------------------

    def reset(self, seed=None, options=None):
        mujoco.mj_resetData(self.model, self.data)
        ob = self.reset_model()
        # gymnasium reset returns (observation, info)
        return ob, {}

    def set_state(self, qpos, qvel):
        assert qpos.shape == (self.model.nq,) and qvel.shape == (self.model.nv,)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.data.time = 0.0
        self.forward()

    def forward(self):
        """Run forward dynamics with mujoco 3.x API"""
        mujoco.mj_step(self.model, self.data)

    @property
    def dt(self):
        return self.model.opt.timestep * self.frame_skip

    def do_simulation(self, ctrl, n_frames):
        self.data.ctrl[:] = ctrl
        for _ in range(n_frames):
            self.forward()

    def render(self,
               mode='human',
               width=DEFAULT_SIZE,
               height=DEFAULT_SIZE,
               camera_id=None,
               camera_name=None):
        if mode == 'rgb_array' or mode == 'depth_array':
            if camera_id is not None and camera_name is not None:
                raise ValueError("Both `camera_id` and `camera_name` cannot be"
                                 " specified at the same time.")

            no_camera_specified = camera_name is None and camera_id is None
            if no_camera_specified:
                camera_name = 'track'

            if camera_id is None:
                try:
                    camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
                except ValueError:
                    camera_id = None

            self._get_viewer(mode).render(width, height, camera_id=camera_id)

        if mode == 'rgb_array':
            data = self._get_viewer(mode).read_pixels(width, height, depth=False)
            # original image is upside-down, so flip it
            return data[::-1, :, :]
        elif mode == 'depth_array':
            self._get_viewer(mode).render(width, height)
            data = self._get_viewer(mode).read_pixels(width, height, depth=True)[1]
            # original image is upside-down, so flip it
            return data[::-1, :]
        elif mode == 'human':
            self._get_viewer(mode).render()

    def close(self):
        if self.viewer is not None:
            self.viewer = None
            self._viewers = {}

    def _get_viewer(self, mode):
        self.viewer = self._viewers.get(mode)
        if self.viewer is None:
            if mode == 'human':
                # For human mode, use passive viewer for full interactivity
                self.viewer = MjViewer(self.model, self.data, use_passive=True)
                # Initialize the viewer to get the window
                self.viewer._init_passive_viewer()
            elif mode == 'rgb_array' or mode == 'depth_array':
                self.viewer = mujoco.Renderer(self.model, height, width)

            self._viewers[mode] = self.viewer
        self.viewer_setup()
        return self.viewer

    def set_custom_key_callback(self, key_func):
        self._get_viewer('human').custom_key_callback = key_func

    def get_body_com(self, body_name):
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        return self.data.body(body_id).xpos

    def state_vector(self):
        return np.concatenate([
            self.data.qpos.flat,
            self.data.qvel.flat
        ])

    def vec_body2world(self, body_name, vec):
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        body_xmat = self.data.body(body_id).xmat.reshape(3, 3)
        vec_world = (body_xmat @ vec[:, None]).ravel()
        return vec_world

    def pos_body2world(self, body_name, pos):
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        body_xpos = self.data.body(body_id).xpos
        body_xmat = self.data.body(body_id).xmat.reshape(3, 3)
        pos_world = (body_xmat @ pos[:, None]).ravel() + body_xpos
        return pos_world
