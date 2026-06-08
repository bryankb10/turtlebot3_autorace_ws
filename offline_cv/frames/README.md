# frames/

Your friend drops saved camera frames (PNG/JPG) from the Gazebo sim here, then
commits them so you (on the Mac) can tune detection offline.

**How your friend grabs ~20 frames on WSL** (one easy way):

```bash
# while the autorace sim is running and publishing the camera topic:
ros2 run image_view image_saver --ros-args -r image:=/camera/image_raw
# press to save, OR record a bag and extract frames:
ros2 bag record /camera/image_raw -o lap_bag
```

Aim for a useful spread, named descriptively so the tools are easy to point at:
`straight.png`, `curve_left.png`, `curve_right.png`, `intersection.png`,
`light_red.png`, `light_green.png`, `obstacle.png`, `parking.png`,
`stopbar.png`, `tunnel_mouth.png`.

A straight-road frame is best for `bev_calibrate.py`.
