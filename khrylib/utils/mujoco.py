from khrylib.utils.math import *
import mujoco


def get_single_body_qposaddr(model, body):
    # MuJoCo 3.x uses mujoco.mj_name2id instead of body_names
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    start_joint = model.body_jntadr[body_id]
    # assert start_joint >= 0
    end_joint = start_joint + model.body_jntnum[body_id]
    start_qposaddr = model.jnt_qposadr[start_joint]
    if end_joint < len(model.jnt_qposadr):
        end_qposaddr = model.jnt_qposadr[end_joint]
    else:
        end_qposaddr = model.nq
    return start_qposaddr, end_qposaddr
