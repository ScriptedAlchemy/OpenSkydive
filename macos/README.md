# OpenSkydive for Mac

The native app uses **DeepSeek-V4.1-Flash-1214** on a private server. It sends
the goal, recent action summaries and one screenshot to the local SSH tunnel
for each decision. It has no cloud or 9B fallback. The Python CLI and its
motor protocol are separate.

## Connect and build

Use a Mac running macOS 14 or later with Xcode or Apple's command line tools.
Your private server needs to advertise the exact model ID above at
`GET /v1/models` and handle JPEG data URLs and OpenAI function tools at
`POST /v1/chat/completions`. Use a trusted server bound to its loopback
interface. Leave the tunnel running.

```sh
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18124:127.0.0.1:18124 user@gpu-host
```

From the repository root in another terminal, run

```sh
cd macos
./build.sh --open
```

The bundle is `build/OpenSkydive.app`. Its default ad-hoc signature can require
fresh permission grants after rebuilding. Set `CODESIGN_IDENTITY` to a local
development identity for consistent signing. In **Models**, choose **Check**
to verify the model ID. The endpoint is fixed to `http://127.0.0.1:18124/v1/`.
The app ignores older motor addresses and refuses redirects.

## Test without accessing the desktop

Run these from `macos/`. The first command runs offline. The second also
sends three generated Chrome toolbar images through the tunnel and checks
whether the predicted Reload coordinates fall inside the button at standard
and Retina resolution, including a cropped view.

```sh
xcrun swift run -c release skydive-selftest
xcrun swift run -c release skydive-selftest --local-vision
```

Both use generated images and simulated input. Neither needs screen or input permissions.

## Use the app

**Run** shows missing permissions. Under **System Settings > Privacy & Security**,
Screen & System Audio Recording allows capture. Accessibility allows macOS
input injection. The model receives pixels only. The app does not inspect
the Accessibility tree, browser DOM or browser automation APIs.

- **Watch only** uses real screenshots but sends no input. Keep private material off the main display.
- **Start** begins a supervised run. The app counts down and shows a border.
  Moving the mouse, scrolling, pressing a key or choosing **Stop** interrupts the run.
  A live run requires the takeover listener. The default limit is two minutes,
  with a hard cap of 100 decisions.
- The model can click, hover, scroll, request another image or zoom, type a
  single line, or use a limited set of keys. Keyboard access can be disabled.
  A new full screenshot follows each input. Zoom coordinates refer to the
  supplied image and include the crop offset when mapped to display points.
- One complete tool call is accepted per response. Invalid calls, model
  mismatches and connection failures stop the run. The model can signal
  completion or ask the user to take over. Requests for approval end the run.
  The instruction to ask before sensitive actions depends on the model.
  Supervise use and avoid contexts where a mistaken action could cause harm.

## Local data

Settings, recent goals and run traces live in
`~/Library/Application Support/OpenSkydive/`. Traces include goals, action
summaries and timings. Frame saving is off by default. The optional token-protected
loopback service supports status, connection checks and stopping a run.
Scripts cannot start a run or retrieve screenshots. The app excludes its own
windows from captures and controls only the main display.
