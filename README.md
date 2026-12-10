# RPS Orca Hand

A robot that plays rock, paper, scissors against a person using the ORCA robotic hand.

Final project for the AI Club, Fall 2026.

> **Status:** Planning. This README describes the intended design. Anything still being decided is listed under [Open questions](#open-questions).

## Docs

- [Setup](docs/setup.md): one environment for the camera, gesture recognition, and the hand
- [Camera](docs/camera.md): RealSense capture and depth filtering
- [Gesture recognition](docs/gesture.md): reading the player's throw
- [Robot hand](hand/README.md): the ORCA hand's throws, on hardware and in the sim

## Overview

A player throws rock, paper, or scissors in front of an Intel RealSense D435i camera. The [MediaPipe Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer) from Google AI Edge classifies the player's hand. At the same time, the robot picks one of the three moves at random and the [ORCA hand](https://www.orcahand.com/) physically forms it. The system then compares the two moves and decides who won.

The robot plays purely at random. Its choice never depends on the player's move.

## How a round works

1. A countdown runs: "rock, paper, scissors, shoot."
2. On "shoot," the player throws a gesture. At the same time, the robot picks rock, paper, or scissors uniformly at random, and the ORCA hand forms that gesture.
3. The camera captures the player's hand and MediaPipe classifies it.
4. The game logic compares the player's move with the robot's and calls the round a win, loss, or draw.

Each round stands alone. There is no running score or best-of-N match.

## Architecture

```mermaid
flowchart LR
    CAM["Intel RealSense D435i<br/>RGB + depth"] --> CAP["Capture + depth filtering<br/>(Tisya)"]
    CAP --> GR["MediaPipe Gesture Recognizer<br/>(Joe)"]
    GR -- "player's move" --> GAME["Game logic<br/>countdown, random pick, winner<br/>(Mark)"]
    GAME -- "robot's move" --> HAND["ORCA hand<br/>(Ruchi)"]
    GAME --> RESULT["Round result<br/>win / loss / draw"]
```

Matthew owns the connections between these blocks: how the vision output reaches the game logic and how the robot's move reaches the hand.

### Computer vision

- **Camera:** Intel RealSense D435i, using both the color (RGB) and depth streams.
- **Depth:** Used to filter out the background so only the player's hand is considered, and to help improve recognition accuracy.
- **Gesture recognition:** We start with MediaPipe's pre-trained gesture model and train a custom one only if accuracy turns out to be poor. The pre-trained labels map to moves like this:

  | Move     | Pre-trained MediaPipe label |
  | -------- | --------------------------- |
  | Rock     | `Closed_Fist`               |
  | Paper    | `Open_Palm`                 |
  | Scissors | `Victory`                   |

### Robot hand

The ORCA hand is the open-source, tendon-driven robotic hand from ETH Zurich's Soft Robotics Lab. Ours is assembled, but its calibration and control have not been tested yet.

## Hardware

- Intel RealSense D435i depth camera
- ORCA hand (assembled, not yet tested)
- Computer(s) to run vision, game logic, and hand control (setup still open, see [Open questions](#open-questions))

## Team

| Member  | Role                                  | Responsibilities                                                                   |
| ------- | ------------------------------------- | ---------------------------------------------------------------------------------- |
| Joe     | Computer Vision: gesture recognition  | MediaPipe Gesture Recognizer: classifying the player's hand as rock, paper, or scissors |
| Tisya   | Computer Vision: camera               | RealSense D435i capture and depth filtering                                        |
| Matthew | Integration                           | Connecting vision, game logic, and the hand, and choosing how the pieces communicate |
| Ruchi   | Hand Deployment                       | The physical rock, paper, and scissors gestures on the ORCA hand                   |
| Mark    | Project Lead                          | Coordination, game logic (countdown, random pick, winner), and remaining loose ends |

## Open questions

- **Compute setup:** One computer running everything, the camera on a separate edge device streaming to a main computer, or two computers (one for vision, one for the hand). The operating system is also open.
- **Integration approach (Matthew):** One program with separate vision, hand, and game modules; separate processes passing messages (for example over ZeroMQ); or ROS 2.
- **Hand control (Ruchi):** A fixed, hand-tuned joint pose for each gesture, or retargeting a human hand pose onto the robot's joints.
- **Showing the result:** On a screen, by audio, through a gesture on the hand, or some combination.
- **Depth and accuracy:** The pre-trained MediaPipe model only takes color images, so how depth feeds into recognition still needs to be worked out.
- **Invalid throws:** What happens when the player's gesture isn't recognized, isn't one of the three moves, or comes too late.

## Stretch goals

- **Custom gesture model:** Train a rock, paper, scissors classifier with MediaPipe Model Maker if the pre-trained model isn't accurate enough.
- **Live demo UI:** A screen showing the camera feed, both moves, and the round result.
- **Hand reactions:** Celebration or defeat gestures on the ORCA hand after each round.
