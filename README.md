# cube-quick-scan

Rubik's Cube scanner & solver with kociemba algorithm.

## Demo

<img src="demo/calibrate-color.png" alt="Color calibration" width="500">

_Calibrate sticker colors._

<img src="demo/scan.png" alt="Scanning a face" width="500">

_Scan cube faces with the webcam._

<img src="demo/auto-orient-face.png" alt="Auto-orienting faces" width="500">

_Automatically orient scanned faces._

<img src="demo/solve.png" alt="Solution" width="500">

_Generate and display the solution algorithm._

## Run

```powershell
uv sync
uv run python main.py
```

## Controls

| Key   | Action                                       |
| ----- | -------------------------------------------- |
| `c`   | Calibrate colors / clear cube while scanning |
| `s`   | Enter scan mode                              |
| `x`   | Solve the scanned cube                       |
| `ESC` | Back / exit scan mode                        |
| `q`   | Quit                                         |
