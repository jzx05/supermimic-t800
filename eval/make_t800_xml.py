"""Build a single self-contained T800 MJCF for mjlab from EngineAI's GMR assets."""
import re, sys
src, dst = sys.argv[1], sys.argv[2]
rd = lambda f: open(f"{src}/xml/{f}").read()
inner = lambda s: re.search(r"<mujoco[^>]*>(.*)</mujoco>", s, re.S).group(1)
top = rd("serial_t800.xml")
assets = re.sub(r"</?asset>", "", inner(rd("assets.xml")))
links = inner(rd("serial_links.xml")) if "<mujoco" in rd("serial_links.xml") else rd("serial_links.xml")
top = top.replace('<include file="assets.xml"/>', assets)
top = top.replace('<include file="serial_links.xml"/>', links)
top = re.sub(r'\s*<include file="serial_(actuators|sensors)\.xml"/>', "", top)
top = re.sub(r"<option[^>]*/>", "", top)
top = top.replace('<mujoco model="engineai_robotics">', '<mujoco model="engineai_t800">')
top = top.replace("<freejoint/>", '<freejoint name="floating_base_joint"/>')
# joint damping/frictionloss defaults: actuator cfg owns damping (matches EngineAI Isaac cfg)
top = re.sub(r'\s*<default class="joint">\s*<joint[^>]*/>\s*</default>', "", top)
# name collision geoms used in bodies: <geom class="collision_X"/> -> named
def name_geom(m):
  cls = m.group(1)
  n = cls[len("collision_"):]
  n = re.sub(r"^(left|right)_fore_foot$", r"\1_foot_fore", n)
  n = re.sub(r"^(left|right)_hind_foot$", r"\1_foot_hind", n)
  return f'<geom name="{n}_collision" class="{cls}"/>'
top = re.sub(r'<geom class="(collision_[a-z0-9_]+)"\s*/>', name_geom, top)
top = top.replace("</mujoco>", """  <sensor>
    <gyro name="imu_ang_vel" site="imu"/>
    <velocimeter name="imu_lin_vel" site="imu"/>
    <accelerometer name="imu_lin_acc" site="imu"/>
  </sensor>
</mujoco>""")
open(dst, "w").write(top)
