# How the parts fit together

`design.md` says what POLAR is for. This file fixes the seams, so that the parts can be written side by side. Plain data types are in `polar/api.py`, reading a run in `polar/rundata.py`, colours in `polar/window/theme.py`.

## Processes

```
window (Qt) ── starts ──> runner (one per run): learner in its main thread
   │   files of the run + control socket          ├─ actor process 1 + YARS
   │                                              └─ actor process 2 + YARS …
   └── starts ──> live player (one): policy + YARS with a window
claude ── polar mcp ──> window socket, or directly to polar.commands if no window is open
```

The runner lives on when the window closes. The window only reads files and sends commands.

## Tasks: `polar/yars.py`, `polar/task.py`, `polar/tasks/`

- `Task` is the base class of a task file; `@reward(weight, text="")`, `@end`, `@measure(low, high, ...)`, `Clock(seconds)`, `observe`, `seconds`, `discount`, `settings`, `teacher(self)`, for tables `states`/`actions`. `mirrored` names the values that change their sign in the mirror (None: she has no mirror image), so a method can share weights between left and right. `build(self, robot)` may change the robot (as JSON) before the simulator reads it, for example by a setting.
- `load_task(path_or_name) -> type[Task]`: a file, or the name of a built-in task ("pole", "svenja"). `tasks() -> list[(name, path, text)]`.
- `describe(task_class, settings: dict | None = None) -> TaskInfo`, without starting a simulator.
- `make_env(task_class, settings: dict | None = None, window: bool = False) -> Env`.
- `polar/conditions.py`: what can be different in a test of a policy, friction and slope, written into the copy of the robot file with which YARS starts (`alter` of `Yars`). A slope is gravity that is turned, against the direction `ahead` of the task. YARS takes no force from outside, so there is no push.
- `explain_commands()` of a task says in words what its function `command` does, for an exported policy.
- Where YARS is: environment variable `POLAR_YARS`, else `"yars"` in `~/.polar/settings.json`, else `yars` on the PATH.

## Policies: `polar/policy.py` (numpy only, no torch)

- `Policy.load(path)`, `.save(path)` (npz), `.kind` "gaussian", "squashed" (SAC, TD3), "categorical" or "table"; `.version`; `.observation_names`, `.action_names`, `.state_names`.
- `policy.act(observation, state, rng, explore: bool) -> (action, log_prob)`, fast: under 0.05 ms for 64+64 neurons.
- `policy.look(observation, state) -> dict`: `layers` (list of activations, input first), `mean`, `spread`, `value` (from the critic, saved along), `probabilities` for discrete ones.
- `policy.layers() -> list[(weights (from, to), bias)]` and `policy.critic_layers()`; `policy.table() -> p(a|s)` (states, actions), `policy.q()`, `policy.visits()`.
- `policy.influence(observation) -> (actions, observations)`: gradient of the mean commands; `policy.attention(observation)`: gradient of the value.
- `policy.without(observations=[], neurons=[(layer, index)], hold={index: value}) -> Policy`: a changed copy for experiments.

- `polar/export.py` puts a policy into a folder for use without POLAR. `polar/export_example.py` is the example in it and may only need numpy.

## Methods: `polar/methods/`, `polar/losses.py`

- `methods() -> list[type[Method]]`, `method(name)`. `Method.name`, `.text`, `.describe(info: TaskInfo) -> dict` with `name`, `text`, `settings` (Setting), `losses` (Term), `metrics` (Metric), all as JSON; `Method.fits(info) -> str`, empty or the reason why not.
- `m = Method(info, settings: dict, losses: dict[name, {"weight", "on"}], reward_weights: dict[name, float], seed)`
- `m.wanted() -> int`: steps it wants before the next update. `m.policy() -> Policy`. `m.explore` True.
- `m.pretrain(fragments) -> dict` of metrics: copies the teacher. `m.update(fragments) -> dict` of metrics.
- `m.change(settings=None, losses=None, reward_weights=None)` during a run; `m.add_loss(file)`: a person's own term, a Python file with `def loss(batch): ...`, also reloads a changed one.
- `m.state() -> dict` / `m.load(state)`: everything to go on exactly, with optimiser and random numbers.
- `m.unfit(policy) -> str`: why the run cannot begin with this policy, or empty. `m.start_from(policy, exploration, rate, steps, more)` takes it over, with the scale of its inputs. PPO: the critic is in the policy file; while it explains less than half of the returns, the policy rests, for at most 5 updates. SAC and TD3: the file has one critic; `Method.more_from(state, policy)` finds the rest in `state.pt` if that belongs to this policy, and only the critics learn for `critics_first` steps. `Method.exploring_like(policy, exploration, settings) -> dict`: settings with which exploration begins as it was.
- `Setting.before`: what runs did that are older than the setting, if that is not the standard. `polar/begin.py` uses it for a run like an older one.
- `pretrain_steps` (whole, 0 = none) is a setting of every method that can copy a teacher.

## Runner: `polar/run/`, `polar/commands.py`, `polar/mcp.py`, `polar/__main__.py`

- `python -m polar run <folder>` starts or continues a run; `polar` opens the window; `polar mcp`; `polar new …` for a run without the window.
- The learner hands out pieces of work of `piece` steps (250) to the actors that are there until `m.wanted()` is reached, waits for all, updates, publishes the new policy. An actor keeps its robot between pieces. So the number of simulators changes the speed, and the results only by chance: an episode goes on in the simulator where it began. More: started at once, get work when ready. Fewer: an actor finishes its piece and closes. A crashed one is replaced and its piece is done again.
- Commands over the control socket of a run (Unix socket in a folder only this user can open, `status.json` names it), one JSON line each way: `{"do": ..., "with": {...}}` → `{"done": ...}` or `{"problem": "..."}`. `pause`, `continue`, `stop` (saves), `change` (`settings`, `losses`, `rewards`, `simulators`), `add_loss`, `lend` / `give_back` (one simulator for Live), `next` (which run begins after this one), `save_policy`, `ping`.
- `polar/commands.py`, class `Commands(runs_folder)`: everything that the window and MCP can do, without Qt: `status`, `tasks`, `task`, `methods`, `method`, `new_run`, `start`, `pause`, `continue_`, `stop`, `settings`, `change`, `metrics`, `episodes`, `policies`, `policy`, `test_policy`, `test_series`, `cancel_test`, `policy_tests`, `export_policy`, `tests`, `random_starts`, `log`, `suggest_parts`, `make_video`, `video_progress`, `cancel_video`, `videos`, `check`, `plan`, `start_after`, `queue`. Returns JSON. The window calls it too, and adds `show` and `picture`.
- `polar/begin.py`: how a run begins. `plan(...)` puts a new run together from the standards or from another run (`like`), and from a policy (`from_run`, `from_policy`). `take_over` gives the policy to the method at the first start. The queue has no file of its own: each run names its follower in `next`, and starts it when it ends as `finished` and its simulators are closed. So together they never use more simulators than one of them. After a stop, a problem or a crash the follower keeps waiting. The link is removed when it has had its turn. A run that is put behind one that has a follower already goes to the end.
- `polar/groups.py`: runs that belong together by their names, `walk-1`, `walk-2` and so on. `groups` finds them for the list of the window, `arrange` puts the list in order. If each run began with the policy of the one before, they are also one `story`: `place` and `policy` translate an update that is counted from the very first run into a run and its own update. Names alone do not make a story, `from` in `config.json` decides.
- `polar/check.py`: what is suspicious about a robot, as `Finding(kind, serious, what, means, do)`. Few false alarms matter more than many findings. `polar/body.py` reads the parts and joints of a robot file as YARS does and moves them without a simulator: 200 random poses show which parts can meet. For a run, every tenth moment of its last three recordings is looked at, if places and turns of at least two parts are recorded as signals.

## Whole runs: `polar/manage.py`

- Archive, bring back, rename, delete, note and star, sizes. `Commands` has `about_run`, `mark`, `rename`, `archive`, `archived`, `bring_back` and `delete_run`; all of them want the exact name. The archive is `<runs folder> archive`, next to the runs and on the same drive, so a run is moved in one step and never copied. Its names stay taken.
- All or nothing: whoever is in the way is found before anything is touched, and if a step fails, those before it are undone.
- Three locks say that a run is used: `runner.lock` (works), `trial.lock` (is tested), `in use.lock` (shown live or filmed, held together by every `Loan` in `polar/live.py`). Whatever else reads a run for a while should hold one too.
- The order of runs (`next`): whoever waited for a run that leaves the list waits for the one before it, and a renamed run is followed by its new name. A run that comes back finds its place among its random starts by the seeds, but does not go back into a queue. The config of a working run is never written; if it names the run in question, the command is refused.
- `Setting(..., before=...)`: what runs do that are older than a setting, so that a standard can become better without changing them. Whoever builds the robot of a run takes its settings from `settings_of(task, config)`.
- `delete_run` uses the Trash of the system (`to_trash`, which tests replace). If that does not work, nothing is deleted.

## The folder of a run

| File | |
|---|---|
| `config.json` | `{"format": "polar-run", "version": 1, "created": ISO time, "task": {"file": name or path, "settings": {}}, "method": {"name": "PPO", "settings": {}}, "losses": {name: {"weight", "on", "file"?}}, "rewards": {name: weight}, "simulators": 2, "seed": 1, "until": steps, "options": {"solver_iterations", "test_every", "stop_when_level"}, "group"?, "next"?, "like"?, "from"?}`: as it is now, with all changes. An option that is missing in an older run is off, and `iterations` in an older run is `solver_iterations`. Runs with several random starts share `group`; `next` is started when this one has finished. `like`: the run whose settings it took over. `from`: `{"run", "policy", "update", "steps", "rate", "exploration"?}`, the policy it began with |
| `task.json`, `method.json` | `TaskInfo` and the description of the method. With a robot: `steps_per_second` (decisions of the policy), `physics_per_second`, `solver_iterations` (standard of a new run) and `robot_solver_iterations` (what the robot file says), see [README](../README.md#decisions-physics-steps-and-solver-iterations). Older runs lack the last three |
| `task.py` | copy of the task file at the start. If the run is like one whose own task file is gone or has changed, `task.file` in its config names this copy |
| `start.npz`, `start.pt` | the policy it began with, and what else belongs to it for SAC and TD3. Its own copies, so the other run may go on or be deleted |
| `status.json` | `{"state": "starting" / "copying" / "running" / "paused" / "stopped" / "finished" / "problem", "update", "steps", "episodes", "simulators": wanted, "working": now, "lent", "steps_per_second", "pid", "socket", "message", "time"}` |
| `metrics.jsonl` | for each update `{"update", "steps", "time", "values": {metric: number}}`. Always there: `return`, `episode length`, `steps per second`, `simulators`, `reward: <term>` (weighted sum per episode), `measure: <name>`; then those of the method |
| `tests.jsonl` | tests without exploration: `{"update", "steps", "time", "episodes", "ends": {reason: number}, "seconds", "values"}`, with the names of `metrics.jsonl` |
| `policy_tests.jsonl` | tests that a person or Claude asked for (`polar/tester.py`): `{"time", "by", "policy", "update", "episodes", "seed", "conditions": only what is unusual, "series": name of a condition or "", "rows": [{"value", "mean", "episodes"}], "cancelled"?}`, one row or one for each value of the series. The runner never touches it |
| `episodes.jsonl` | `{"episode", "steps", "update", "actor", "length", "return", "ended", "rewards": {term: unweighted sum}, "measures": {}, "recording"?: file}`; `"teacher": true` for walks of the teacher |
| `changes.jsonl` | `{"time", "steps", "update", "by": "person" / "claude" / "polar", "what": {path: [old, new]}, "why"?}` |
| `policies/` | `00000120.npz` (number of the update) at intervals, `best.npz`, `last.npz` |
| `recordings/` | some episodes step by step, npz: `observations`, `actions`, `means`, `spreads`, `rewards` (T, R), `values`, `states`, `signals` (T, S), `signal_names`, `ended`, `version`. At most 100 are kept |
| `state.pt` | everything to continue; written to a new file first, then renamed. It names its reward terms: if the task has others now, half-collected steps are dropped |
| `marks.json` | `{"note"?, "star"?}`, written by whoever manages the runs, also while the run works |
| `live.log` | what the process of the Live tab said |

## Window: `polar/window/`

- `run_menu.py`: the menu of a run and its questions. If the chosen run disappears, the window shows it under its new name (it has the same `created`) or else its neighbour; without any run, panels get `show_run(None)`.
- `app.py`: the window, list of runs, tabs, a timer that refreshes. `new_run.py`: the dialog for a new run, also like another one; it asks `plan` again whenever something changes on which other values depend. `waiting.py`: the queue below the list. `forms.py`: forms from `Setting` and `Term`. `rates_box.py`: how decisions, physics steps and solver iterations belong together, below the field for the last; its words come from `polar/rates.py`, as do those of the terminal, MCP and an export. `plots.py`: curves. `door.py`: the socket for MCP.
- A panel is a `QWidget` with `title`, `show_run(run: RunData | None)` when another run is chosen, `refresh()` about once a second while it is visible and there is something new. It never waits for anything: whatever takes longer than 20 ms runs elsewhere. A panel may take `actions`, `commands` or `folder` in its constructor (passed by name); the window calls its `close()` at the end.
- A field of a widget must not have the name of a virtual function of Qt, such as `metric` or `event`: Qt then calls the field. A test looks for them.
- Task, Method, Learn, Compare in `task_panel.py`, `method_panel.py`, `learn_panel.py`, `compare_panel.py`. Policy, Episodes, Live in `policy_panel.py`, `episodes_panel.py`, `live_panel.py`, and `polar/live.py` for the player process.
- Video in `video_panel.py`. `polar/story.py` suggests the parts, for one run or for a whole story. `polar/video.py` films and draws, and knows no certain robot: a task says in `video` (`Video` in `polar/task.py`) what is shown, and `usual_title`, `feet_of`, `rows_of`, `figures_of` and `camera` work out the rest. `polar/drawn.py` draws tasks without YARS, also for Live. `VIEWS` are the places of the camera as shares of the distance of the front camera, `ROUND` those that go round the robot, `turns` how often in each part. `polar/video_job.py` is the process that does it beside the window: one at a time, its state is in `videos/.work/status.json`, `videos/.work/lock` is held as long as it works. It ends when its standard input does, that is, when whoever began it is gone.
- `robot_check.py` shows the findings of `polar/check.py`, `notify.py` sends the messages of macOS. Tests never send one, because they have no screen.
- `python -m polar.fake <folder>` makes a run with invented data in this format, to work on the window without a robot.
