# Running OpenSkydive in a sandbox

The safest way to try the model is to give it a desktop of its own. On Linux
that is a virtual X display: a second, invisible screen with its own pointer
and keyboard focus. Nothing the model does there can touch your real session.

## A virtual display

Install a virtual X server and a small window manager:

```bash
sudo apt install xvfb openbox python3-tk
```

Start a 1920x1080 display (the resolution the model was trained on) and put
something on it:

```bash
Xvfb :99 -screen 0 1920x1080x24 -nolisten tcp &
DISPLAY=:99 openbox &
DISPLAY=:99 python3 tools/click_target.py &
```

Point the harness at that display:

```bash
openskydive doctor --display :99
openskydive run "Click the Save button" --display :99
```

Any X11 application works the same way: start it with `DISPLAY=:99`.

## Watching it

The display is invisible by default. Two ways to see what happens:

- **Look at the frames.** `openskydive doctor --display :99` saves the current
  frame to `openskydive-doctor.jpg`, and `openskydive run ... --save-frames`
  saves every frame the model saw next to the trace.
- **Attach a viewer.** Any VNC server that can export an existing X display
  works, for example:

  ```bash
  sudo apt install x11vnc
  x11vnc -display :99 -localhost -forever -shared &
  ```

  then connect a VNC viewer to `localhost:5900`. Keep `-localhost` so the
  session is not exposed to your network.

In a sandbox the "move the mouse to stop" safeguard watches the *virtual*
pointer, which you are not holding, so stop a run with Ctrl+C in the terminal.

## Cleaning up

```bash
pkill -f "Xvfb :99"
```

## Going further

A virtual display isolates input and screen, but applications on it still run
as your user and can read your files. For anything beyond clicking around in a
test app, use a real VM or a container with its own user and no access to your
home directory.
