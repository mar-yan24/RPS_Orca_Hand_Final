# Setup

One uv venv runs the camera, gesture recognition, and the ORCA hand. Run everything from the repo root.

## 1. Create the venv

```sh
uv venv --managed-python --python 3.12 ~/.venvs/orca-vision
PY=~/.venvs/orca-vision/bin/python
```

Set `PY` again in each new terminal.

## 2. Install

```sh
uv pip install --python $PY numpy opencv-contrib-python mediapipe scikit-learn pytest
uv pip install --python $PY "orca_core @ git+https://github.com/orcahand/orca_core@4d7cd9a3820a5b566023d92d99c67e6305c0c3a4" "mujoco>=3.13" "imageio[ffmpeg]"
```

The sim needs a local clone of orca_sim:

```sh
git clone https://github.com/orcahand/orca_sim.git ../orca_sim
git -C ../orca_sim checkout 05e00dafd0a6eb2186d69d4e351c252a7bcffadd
uv pip install --python $PY -e ../orca_sim
```

## 3. Camera (only where the RealSense plugs in)

Linux or Windows:

```sh
uv pip install --python $PY pyrealsense2
```

Mac: `brew install libusb`, then install a pyrealsense2 2.59.2 wheel from a teammate, or build one (below).

```sh
uv pip install --python $PY /path/to/pyrealsense2-2.59.2-*.whl
```

<details>
<summary>Build the Mac wheel (10 to 20 minutes)</summary>

```sh
brew install cmake pkg-config
git clone --depth 1 --branch v2.59.2 https://github.com/IntelRealSense/librealsense.git ../librealsense
cd ../librealsense
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON_BINDINGS=ON \
  -DPYTHON_EXECUTABLE=$HOME/.venvs/orca-vision/bin/python -DFORCE_RSUSB_BACKEND=ON \
  -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_TOOLS=OFF -DCHECK_FOR_UPDATES=OFF
cmake --build build -j8

# Intel's wheel script grabs a misnamed module that points at the build folder. Fix both.
mkdir -p stage
cp -L build/Release/pyrealsense2.cpython-312-darwin.so build/Release/librealsense2.2.59.dylib stage/
chmod u+w stage/*
BUILD_RPATH=$(otool -l stage/pyrealsense2.cpython-312-darwin.so | awk '/LC_RPATH/ {getline; getline; print $2}')
install_name_tool -delete_rpath "$BUILD_RPATH" -add_rpath @loader_path stage/pyrealsense2.cpython-312-darwin.so
codesign --force -s - stage/*
(cd wrappers/python && uv run --no-project --python 3.12 --with build python build_wheel.py --build-dir "$PWD/../../stage")

uv pip install --python $PY wrappers/python/dist/pyrealsense2-2.59.2-*.whl
cd ../RPS_Orca_Hand_Final
```

The wheel is in `../librealsense/wrappers/python/dist/`. Keep it to share, or delete `../librealsense`.

</details>

On a Mac, the camera needs `sudo`. See [camera.md](camera.md).

## 4. Gesture models

```sh
PYTHONPATH=src $PY scripts/download_models.py
mkdir -p data/gestures
curl -L -o data/gestures/rps_data_sample.zip https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/rps_data_sample.zip
unzip -q data/gestures/rps_data_sample.zip -d data/gestures
PYTHONPATH=src $PY scripts/train_gesture_classifier.py
```

## 5. Check it works

```sh
# Tests
PYTHONPATH=src $PY -m pytest -q

# Hand without hardware
$PY hand/rock_paper_scissors.py --backend mock --move 2

# Play against the hand sim on a webcam
PYTHONPATH=src $PY scripts/try_throw.py --webcam --robot sim
```

Next: [gesture.md](gesture.md) for the gesture code, [hand/README.md](../hand/README.md) for the hand.
