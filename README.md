# POLAR

**Policy learning and analysis for robots.** A window for reinforcement learning on complex robots: pick a method, put the reward and the loss together, follow the learning with all its numbers, change almost anything while it runs, and look into the policy while it controls the robot.

![The Learn tab: return, reward terms, measures of the walk, and the numbers of the policy and the critic](doc/pictures/learn.png)

The first robot is Svenja, a simulated ant with six legs and 24 joints. She learns to walk like an ant: long, even steps, and feet that hold the ground. The [tutorial](doc/tutorial.md) shows how she gets there from a network of random numbers, in four lessons.

[![Svenja after four lessons](doc/pictures/walk.gif)](https://www.youtube.com/watch?v=1z0EowgQ8gU)

**[Watch how she learned it](https://www.youtube.com/watch?v=1z0EowgQ8gU)** (video, 1:50): from her first fall to a minute of walking, with her neural network and her feet on the ground next to her.

**A minute of walking, rendered in Blender:** [Svenja](https://www.youtube.com/watch?v=k7mSkt_nWgU) and [a humanoid robot](https://www.youtube.com/watch?v=FDYlXsFuEdo) that learned with POLAR as well, in the project [human-walk](https://github.com/kzahedi/human-walk).

## What it can do

- **Methods:** PPO, SAC, TD3, and Q-learning with a table for small tasks.
- **Reward:** a task is one Python file. Every reward term has a name, a weight and an explanation, and the weights can be changed during a run. The window shows at once what the last episodes would have earned with the new weights.
- **Loss:** a list of terms with weights, for example policy, value, entropy, distance to a teacher, or size of the weights. Your own term is a Python file with one function, `loss(batch)`.
- **Measures:** what matters but is not rewarded, such as how much the feet slide. They show whether a policy only exploits the reward.
- **Policy:** the network with its structure and weights, for each saved version, or the matrix p(a|s) with labels for a table.
- **Episodes:** each recorded episode step by step, with what the critic expected, the surprises, the commands and the contacts of the feet.
- **Live:** the policy controls the robot while you watch its neurons. Disturb it, switch off a sensor, hold a value.
- **Symmetry:** if a robot is its own mirror image, left and right can share their weights. That halves what has to be learned.
- **Several simulators at once**, and their number can be changed during a run.
- **Tests without exploration:** a run tests its policy by itself every so many updates, always from the same starts, and shows the results as a second curve. The best policy is chosen by these tests.
- **Tests whenever you like:** any saved policy, also with less friction or uphill, and as a series over several values. The results are kept with the run.
- **Export:** a policy as a folder with numbers, names, ranges and an example that needs only numpy, to use it without POLAR.
- **Levelled off:** POLAR says when the return has stopped growing. If you like, the run ends then.
- **Several random starts:** the same run several times with other random numbers, one after the other, to see what was luck.
- **A run like another one:** takes over all its settings, and you change what shall be different. POLAR lists the differences, and the run remembers which one it is like.
- **A learned policy to begin with:** a new run can go on from the best, the last or any kept policy of another run, also with other rewards.
- **A queue:** a run can wait until another one has finished.
- **Tidy up:** a right click on a run archives, renames or deletes it, gives it a note or a star, or frees up space.
- **MCP:** Claude and other assistants can use everything the window can.

![The Policy tab: the network that lets Svenja walk, with its strongest connections](doc/pictures/policy.png)

## Start

POLAR needs Python 3.11 or newer. It was developed on macOS; Linux has not been tried yet.

```sh
git clone https://github.com/kzahedi/POLAR.git
cd POLAR
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/polar
```

"New run" and the task "Pole on a cart" work at once, without a simulator. The pole is balanced after a few seconds of learning.

The same from the command line:

```sh
.venv/bin/polar new pole --name first --until 200000 --start
.venv/bin/polar status first
.venv/bin/polar check first
```

A run with the same settings, and after it one that begins with the best policy of the first:

```sh
.venv/bin/polar new --like first --name second --start
.venv/bin/polar new --from first --name third pole --after second
.venv/bin/polar queue
```

If the run that others wait for is stopped or has a problem, they wait until it has gone on and finished. `polar after third` takes a run out of the queue.

`polar check` says what is suspicious about the robot of a run: parts that pass through each other, joints that are too weak, feet without friction, frequencies that do not fit together and more, each with what to do. With `--task` it looks at a task or a robot file of YARS before there is a run. The window shows the same when you make a run and in the tab Task.

On a Mac a message tells you when a run is finished, has a problem or has levelled off, as long as the window is open. The switch for it is at the lower left.

Runs work in the background and go on when the window is closed. Each is a folder in `~/POLAR/runs` with plain files (JSON, JSON lines, npz), so they are easy to read with other programs. For another place, such as a large drive, add `"root": "/path/to/folder"` to `~/.polar/settings.json`; runs and videos are kept there. A run keeps everything it records until you delete it with `polar delete`.

Runs whose names differ only in the number at the end, such as `walk-1` and `walk-2`, stand together in the list. A click on their common name folds them.

A right click on a run in the window shows what can be done with it. The same in the terminal:

```sh
.venv/bin/polar mark first --star --note "balances after 20 updates"
.venv/bin/polar rename first pole-best
.venv/bin/polar archive pole-best      # out of the list, nothing is lost
.venv/bin/polar bring-back pole-best
.venv/bin/polar space pole-best        # what takes the room
.venv/bin/polar delete-run pole-best   # into the Trash, after a question
```

The archive is the folder `runs archive` next to `runs`. A run that is working, tested, filmed or shown live cannot be moved, renamed or deleted.

## Svenja

Svenja needs the simulator [YARS](https://github.com/kzahedi/YARS). Tell POLAR where its program is, in `~/.polar/settings.json`:

```json
{"yars": "/path/to/yars"}
```

```sh
.venv/bin/polar new svenja --method PPO --simulators 2 --start
```

So she begins by copying a calculated walk and improves it. How she learns to walk without it is in the [tutorial](doc/tutorial.md).

### Decisions, physics steps and solver iterations

Three numbers say how finely a robot is simulated, each one within the one before. For Svenja:

| | | Set in |
|---|---|---|
| Policy decisions | 50 per second | robot file, `frequency` of the `controller` |
| Physics steps | 200 per second, so 4 for each decision | robot file, `frequency` of the `simulator` |
| Solver iterations | 125 within one physics step while she learns, 250 in tests, videos and Live | option `solver_iterations` of a run; robot file for the 250 |

The solver of YARS goes over all joints and contacts many times within one physics step, so that the forces fit together better each time. That is a number and no frequency: the simulated time stands still meanwhile. With 125 instead of 250, learning takes a bit more than half of the time, and she walks nearly the same. 0 means the number of the robot file. Runs of an older POLAR call the option `iterations`.

There must be a whole number of physics steps for each decision, otherwise YARS ends as soon as it is started. `polar check` says so.

An update is something else: the network changes, for Svenja once in 8,000 decisions, which are 160 simulated seconds. Where POLAR says only "step", it means one decision.

Use a YARS from 26 December 2026 or later (`afcc499f`). Older ones lack her evening sky and the floor of plates, or let the plates jump when the camera goes round her, and those before 25 December (`e88f5cfb`) also lack `damping`, which makes joints driven by torques hold like muscles.

Her skin with the glowing lines is painted by a program and only changes how she looks. The legs that step together have the same colour: blue for front left, middle right and hind left, orange for the others.

Does she need the grip? This lets the newest policy walk twice at each value; the window has the same in the tab Policy under "Test":

```sh
.venv/bin/polar test svenja-1 last --series friction --values 0.5 0.75 1 1.5 2
```

Friction and slope can be changed. A push cannot: YARS moves a robot only by its own motors.

## Videos

```sh
.venv/bin/polar video svenja-1 0 20 100 --title "Svenja learns to walk"
```

This films the policies of these updates and puts next to the robot which feet stand, how active the network is, and where on the learning curve she is. It works for every task: a robot without sensors in its feet shows what its policy does instead, a table takes the place of the network, and the cameras go by the size of the robot and by where it walks. All three views show the same walk. More words and slow motion:

```sh
.venv/bin/polar video svenja-1 "0==Her feet still slide." "100==Now they hold." --views side front top --slow 2
```

If a robot has learned in several runs, each beginning with the policy of the one before, call them `walk-1`, `walk-2` and so on. POLAR then knows them as `walk`, and a video tells the whole story: the updates are counted from the very first run, and the learning curve shows all of them side by side, each with its own rewards.

```sh
.venv/bin/polar video walk                       # the beginning, and what each run has brought
.venv/bin/polar video walk 0 200 "700=She walks"  # updates of all runs together
```

In the Video tab choose "walk, all runs" above the learning curve.

![The Video tab with the learning curve of four lessons and a preview](doc/pictures/video.png)

The views are `front`, `side`, `top` and `low`, which goes round the robot: half way in each part of the video, or as often as `--turns` says (0.1, 0.25, 1, 2; with 0 it stands still).

It needs `ffmpeg`. For a robot in YARS, its window opens for a moment for each view; a task without YARS is drawn, and there is one view of it. The file is put in the folder `videos` next to the runs.

The Video tab of the window does the same: click on the learning curve to choose the policies, or let POLAR suggest them, write the words, look at a preview, and go on working while the video is made. Finished videos are listed there too.

## A humanoid

![The humanoid after learning](doc/pictures/humanoid.gif)

The second robot is a humanoid of 1.75 m and 72 kg. Its joints are moved by torques, 21 of them by the policy, and it learns to walk like a person: heel first, with bent knees in the swing and arms that swing against the legs.

```sh
.venv/bin/polar new humanoid --method PPO --simulators 4 --start
```

As with Svenja, a run begins by copying a calculated walk. With `pretrain_steps` 0 it begins with random numbers instead. In our run it then walked for 20 seconds without a fall after about 3 million decisions. What is natural comes from curves of walking people for the hips, knees and ankles; the rewards ask to stay near them and leave the rest to the learning.

The task `humanoid_path` goes further: walk along a winding path at a wanted speed, from 0.7 to 1.3 m/s, which is how fast people like to walk. The robot is told a wanted velocity and a wanted direction, and the window of YARS shows both on the ground, as an arrow and a ring with a tip, together with the path. As in people, the steps get shorter and slower when it strolls, the feet point a little outwards and in a curve along the curve, and the arms swing further back than forward.

```sh
.venv/bin/polar new humanoid_path --method PPO --simulators 4 --until 12000000 --start
```

Our run had `pretrain_steps` 0, so it began with random numbers. After 12 million decisions the robot walked along winding paths, circles and a figure eight with a radius of 2 m for the full 20 seconds, with steps about as long as those of a person. It then learned more in a second run that began with this policy ("Policy to begin with" under "New run" in the window), with these settings of the task:

| Setting | Second run | What it learns |
|---|---|---|
| `stops` | 0.2 | to stand, to set off and to stop |
| `narrowest`, `slowest` | 1 m, 0.4 m/s | tight corners, for which it slows down, and strolling |

After 8 million more decisions it did all of this without a fall in our tests, but it still kept its knees straighter than a person does. The setting `likeness` compares the legs more strictly. Going from 12.5 to 7 degrees helped a robot whose legs were already within about 4 degrees of a person's; this one, at about 7 degrees, had it in the second run too and did not get closer.

Begin with `stops` 0: a new robot that has to stand first falls as soon as it shall go, and hardly learns to walk. And give costs for what looks wrong rather than rewards for what looks right, if standing still would earn the reward too: with a reward for straight feet, our robot learned to hop with its feet side by side.

Any task can use these marks: call `self.show_target(vx, vy, direction)` in each step and `self.show_path(points)` at the beginning of an episode.

A run can also begin with a policy that has learned in a simpler task. If the new task observes more, the additional observations have no effect at first, so the robot can do what it could before.

Both tasks need a YARS from the evening of 26 December 2026 or later (`3fef48fa`), which has the parts of the robot and the marks on the ground.

## A project of its own

A project can bring its own robots and tasks and use POLAR as it is, without a change to it:

- **Its tasks:** a Python package that names them in its `pyproject.toml`. Once it is installed beside POLAR, they are in the list of tasks like the built-in ones.

  ```toml
  [project.entry-points."polar.tasks"]
  my_walk = "my_package.task"
  ```

- **Its folder:** with the environment variable `POLAR_HOME`, POLAR keeps settings, runs and videos in that folder instead of `~/.polar` and `~/POLAR`, and its window can be open beside the usual one.

## Your own task

```python
from polar.task import Task, end, measure, observation, reward
from polar.api import Channel


class Cart(Task):
    """A cart rolls to the middle and stays there."""

    name = "Cart"
    seconds = 10
    actions = [Channel("force", -1, 1, "N")]

    def begin(self):
        self.x, self.v = self.rng.uniform(-1, 1), 0.0

    def move(self, action):
        self.v += 0.02 * float(action[0])
        self.x += 0.02 * self.v

    @observation(-2, 2, "m")
    def place(self):
        return self.x

    @observation(-2, 2, "m/s")
    def speed(self):
        return self.v

    @reward(1.0)
    def in_the_middle(self):
        """1 in the middle, less further away"""
        return 1 - min(1.0, abs(self.x))

    @measure(0, 2, "m")
    def distance(self):
        """Distance from the middle at the end"""
        return abs(self.x)

    @end
    def gone(self):
        return abs(self.x) > 2
```

Save it as `cart.py` and choose the file under "New run", or type `.venv/bin/polar new cart.py --start`. For a robot in YARS, `robot = "robot.json"` takes the place of `actions` and `move`; `polar/tasks/svenja` is a complete example.

Videos of your task work as they are. To choose yourself what they show, add `video`; whatever you leave out is worked out from the robot:

```python
from polar.task import Foot, Highlight, Video

    video = Video(
        learns="to walk",  # the title: "cart-1 learns to walk"
        feet=(Foot("left foot", "contact left foot"), Foot("right foot", "contact right foot")),  # name, and sensor in the robot file
        highlights=(Highlight("Speed", "speed", "{:.1f} m/s"),),  # at most two measures in large figures
        views={"side": ((0, -3, 1.4), (0, 0, 1))},  # where the camera stands and what it looks at, in m from the robot
    )
```

## With Claude

`polar mcp` speaks the Model Context Protocol on standard input and output. For Claude Code:

```sh
claude mcp add polar -- /path/to/POLAR/.venv/bin/polar mcp
```

If the window is open, everything goes through it, so you see what happens. Every change is written down with who made it and why.

## More

- [doc/tutorial.md](doc/tutorial.md): Svenja learns to walk from nothing, step by step
- [doc/design.md](doc/design.md): what POLAR is for, and why it is built this way
- [doc/architecture.md](doc/architecture.md): the parts and how they fit together, for a new method or a new panel
- Tests: `.venv/bin/pip install -e ".[test]"`, then `.venv/bin/python -m pytest`

MIT licence, see [LICENSE](LICENSE).
