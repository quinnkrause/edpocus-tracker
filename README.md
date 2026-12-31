# EDPOCUS Tracker

Tracks a marker-cube "probe" on a mannequin with one webcam, projects the anatomy onto the mannequin, and drives the
EDPOCUS ultrasound trainer (`ui/tracker-probe.js`) over `ws://localhost:8765`.

## Run

Download `EDPOCUS-Tracker.exe` from the latest release and double-click it. Windows may say "Windows protected your PC"
because the app is not signed: choose **More info → Run anyway**. Settings and calibrations are kept in
`Documents\EDPOCUS Tracker`.

## Setup, in order

1. **Print sheets.** Print page 1, the calibration board, at 100 % (the line at the bottom must measure 100 mm).
   Fix 3–6 of the 3D printed mannequin tiles on surfaces that face the camera, around the scanning area. (Pages 2 and
   3 are a paper stand-in for the printed tiles and probe: tape the cube to a pen, face 11 = probe marker side.)
2. **Camera.** Put the camera 1.2–1.4 m up, beside the mannequin and looking down at it about 30° from vertical, so
   the cube shows two faces. Choose it and a *mode* (`auto`, `720p 60`, `1080p 30`, or MSMF) in *Camera*. Let **Focus**
   autofocus on the mannequin, then uncheck it to lock sharpness. Uncheck **Exp**, lower exposure until moving markers
   stay sharp, and raise **Gain** to keep the picture bright. On Windows, **Driver...** opens the webcam dialog (turn
   off *Low Light Compensation* on Logitech cameras if frame rate drops). **Calibrate camera**: move the calibration
   board slowly through the whole picture, tilted every way, until 18 views are taken.
3. **Map markers** with the mannequin in place and nothing covering the markers. Repeat if a marker is moved on the
   mannequin; moving the whole mannequin is fine.
4. **Printed probe** is already set: 40 mm cube, scanning face 130 mm below its centre. Only for a pen, use **Find
   tip**: hold the pen tip still in one spot (a dimple or a coin edge) and swing the pen around it for 10 s.
5. **Register**: touch the pen tip on each landmark (sternal notch, xiphoid, right and left ASIS) and press its
   button; hold still for a second. Then **Surface sweep**: glide the tip over the chest and abdomen for 20 s.
6. **Projector** (optional): choose its display, **Open**. With the mannequin moved aside, lay the calibration board
   in the light and press **Capture board**; move and tilt the board to 4–6 different places across the light,
   capturing each time; then **Solve**. Tick what to project.
7. **Open trainer** (`https://edpocus.com/pocus/?tracker=auto`). If Chrome asks to let the site reach apps on this
   device, allow it. Space = freeze, ← → = previous/next view.

## Develop

```
pip install -r requirements.txt
python -m edpocus_tracker --sim                 # simulated camera and projector
python -m edpocus_tracker --selftest report.txt # end-to-end test on synthetic images
python tools/extract_probe.py Probe.stl edpocus_tracker/assets/probe.npz
python tools/extract_body.py <meridian-echo>/pocus/data/regions/ct_trunk edpocus_tracker/assets/body.npz
```

Pushing to `main` builds `EDPOCUS-Tracker.exe` on GitHub (Windows), runs the self-test on the built app and publishes
a release. Body data: CT from the TotalSegmentator dataset (case s1045, CC BY 4.0), as used by the trainer.
