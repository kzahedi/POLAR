# POLAR: policy learning and analysis for robots

Design, 25 December 2026. Items marked *(proposal)* were not asked for in these words.

## Intent

A program with a window in which a person picks a reinforcement learning method for a complex robot, sets up reward and loss, follows the learning with all its metrics, and analyses the policy while it controls the robot. First test: Svenja, a simulated ant with 24 joint commands in YARS. Evolution made it walk, but its feet slide.

**Built around reinforcement learning.** One agent learns from its own experience, step by step. So the window is not about populations, individuals or generations, but about the loop of RL:

| Question | Where |
|---|---|
| What does the agent see, do and get? Observations, actions, reward, end of an episode, discount | Task |
| How does it learn? Method, networks, loss, exploration, size of the updates | Method |
| Does it learn, and if not, why? | Learn |
| What did it experience? Single episodes, step by step | Episodes |
| What has it learned? Policy and value function | Policy |

**Goals**

- Choose the method, reward, loss, network and inputs in the window, and change what can be changed while it learns.
- See why learning works or fails, not only whether the return rises.
- Look into the policy: its structure and weights, or its table p(a|s) with labels, and what it does while the robot walks.
- Two simulators at first. Their number can be changed at any time during a run.
- Everything that the window can do is also possible over MCP, so Claude can set up, watch and adapt runs.
- Public, and usable for other robots in YARS.

**Not in the first version:** other simulators, learning from camera pictures, training on several computers, real robots.

**It would have failed if** the curves look good while nobody can see that the ant exploits the reward, or if a new robot or method needs changes in the program itself.

## Approaches

| | For | Against |
|---|---|---|
| All in Python | one language, no connection between two programs, familiar to others | several simulators at once and a smooth window need more care |
| **Java window, Python trainer (chosen)** | fast simulators and policy in Java, one installed app with a window; PyTorch does the gradients | two languages, one connection to look after; everything in Java is written anew |
| All in Java | one program | gradients for every method and every loss term by hand |

## Parts

```
 Claude ── MCP ──┐
                 ▼
 Window (Java) ──── local connection ──── Trainer (Python, PyTorch)
   │  policy runs here                      loss, gradients, metrics
   ├── YARS 1                                    
   └── YARS 2 …                             
```

- **Java** runs the simulators, the experiment (inputs, reward, end of an episode) and the policy itself. So nothing has to cross between the two programs in every step of the robot, and analysing works without the trainer.
- **Python** gets finished pieces of experience, calculates loss and gradients, and returns new weights and metrics.
- **The connection:** a socket in the file system that only this user can open. Each message is one line of JSON, then the numbers as 32-bit floats. The trainer first describes its methods: settings, loss terms and metrics with names, units, limits and explanations. The window builds its forms and curves from that, so a new method needs no Java.
- **Check:** the same weights and inputs must give the same commands in Java and PyTorch, to 0.00001. This is tested, and also checked at the start of every run.

## The experiment

One Java file for each task:

```java
class SvenjaWalk extends Experiment {
  SvenjaWalk() {
    robot("ant-3.json"); seconds(20);
    inputs("(sensor|contact binary) *");
    clock(5.5);                                  // sine and cosine of the step rhythm, in s
    reward("forward", 1.0, () -> min(speed(), 0.5));
    reward("sliding feet", -0.5, this::sliding);
    reward("rocking body", -0.2, this::rocking);
    end("fell", () -> height.now() < 0.6);
    reference("walk.json");                      // the calculated walk
    measure("Step length", 0, 3, this::stride);  // shown, but not rewarded
  }
}
```

- Every reward term is saved unweighted. Its weight can be changed during a run.
- Measures are not rewarded. They show whether the ant exploits the reward. For Svenja these are the measures used in the evolution, with slipping always compared with the real speed.

## Learning

**Methods:** PPO first, then a table method (Q-learning, with p(a|s) from the values by softmax), then SAC and TD3.

**States and actions for a table:** the experiment names them, for example `state("pole angle", -12, -4, 0, 4, 12)` with the borders of the ranges, and `action("push left", ...)`. A table suits tasks with few inputs, such as the pole balancer. Svenja has 30 inputs; even with 3 ranges each, that would be about 200,000,000,000,000 states. So her policy is a neural network, unless an experiment boils her inputs and actions down to a few, such as "which legs stand" and "which leg lifts next".

**Loss:** a list of terms with weights, which can be changed during a run from the next update on.

- PPO brings: policy (clipped), value, entropy.
- For every method *(proposal)*: distance to the reference walk; jerky commands; left and right not alike; size of the weights, which later helps to get small networks.
- Own terms: a Python file with one function that gets the data and the outputs of the networks and returns a number. It appears in the list with a weight and its own curve. Changed code is loaded while the run is paused.

**Networks** *(proposal)*: policy with two hidden layers of 64 tanh neurons, a separate one for the critic. The critic may also see what the policy does not, such as body speed. Both sizes can be set.

**Start** *(proposal)*: the policy first learns to copy the calculated walk, then the reward takes over. Can be switched off.

**Simulators**

- The number can be set from 1 up to the processor cores less two. It starts at 2.
- More: new ones start at once and join with their first episode. Fewer: a simulator finishes its episode and closes. No data is lost.
- PPO always learns from the same number of steps per update, whatever the number of simulators. More of them only make it faster.
- Watching the robot uses one of them. The total never goes above the number that was set.
- Measured: one YARS gives about 600 steps per second for Svenja. Two would need about 14 minutes for a million steps if they do not slow each other down; the time for learning comes on top.

## The window

**Task:** robot, observations (with their usual ranges and whether they are normalised), actions, reward terms with weights, reasons for the end of an episode, discount. A test drive with random actions or with the reference walk shows what each reward term gives before any learning.

**Method:** the RL method with its own settings, the networks, the loss terms with weights, exploration, simulators. It says which methods fit the task: a table needs few states, SAC and TD3 need continuous actions.

**Learn:** start, pause, continue, stop. Curves for

- return and length of the episodes, with and without exploration; each reward term; each measure
- each loss term, and the size of its gradient
- the policy: how far it moved per update (KL), share of clipped updates, entropy, spread of each joint
- the critic: explained variance, expected against actual return; for SAC and TD3 also the size of the Q-values, which shows overestimation
- the data: advantages, filling of the replay memory, steps per second, number of simulators

Changes during a run are marked in the curves. Warnings in plain words *(proposal)*, for example "The policy changes too much per update", with what usually helps.

**Episodes:** any episode as a timeline that can be scrubbed: reward by term, value expected by the critic, advantage (which moments the method takes as good or bad), actions with their spread, observations, step pattern. The moments with the largest surprise of the critic can be jumped to.

**Live:** the robot walks in YARS next to the window, controlled by the present or any saved policy.

- the same signals as in Episodes, now
- which observations influence which joint at this moment (gradients of the policy), and what the critic pays attention to (gradients of the value)
- experiments: switch off an observation, a neuron or a leg; hold a value; push the robot; exploration on or off, or stronger
- pause, single steps, saving as CSV

**Policy:** what the policy itself looks like. The tab shows what fits the kind of policy, for the present one, or any saved one:

- *A neural network:* its structure, with inputs and joints by name, layer by layer. The colour of a connection shows its sign, its thickness the weight. Clicking a neuron shows only its connections. The same weights also as a matrix for each layer, with names and values, because a picture with thousands of connections is hard to read; weak connections can be hidden.
- *A table p(a|s):* the matrix with the states as rows and the actions as columns, both with labels, for example "pole leans left, falls slowly" and "push right". Colour and number show the probability, each row adds up to 1. Rows can be sorted and searched, and show how often the state was visited, so that rows without experience are not taken seriously.
- While the robot moves: the active neurons, or the present row and the chosen action, light up.
- During learning: the difference from an earlier policy.
- *The value function* in the same way: the critic as a network, or for a table the values Q(s, a) next to p(a|s). For two chosen observations, a map shows value and action over their ranges.

**Compare:** curves and measures of several runs, and two saved policies from the same starts.

## MCP

`polar mcp` passes on what Claude asks to the open window. Tools: `status`, `experiments`, `methods`, `new_run`, `pause`, `continue`, `stop`, `settings`, `change_settings` (also rewards, loss weights and the number of simulators), `metrics`, `policies`, `policy` (structure and weights, or the table), `test_policy`, `experiment_on_policy`, `picture`. Each action is visible in the window.

## Saving

One folder for each run: settings with every change and its time, metrics and episodes as CSV, and policies at regular intervals plus the best. A run can be continued after a crash or a restart from its last saved state, including the state of the optimiser.

## Written from scratch

Nothing is taken from NMODE: no code, no window parts, no look, no file formats. The connection to YARS is written anew from the description of its protocol in YARS. The pole balancer for the tests is written anew too. The window gets a look of its own.

From outside come only the robot model of Svenja and the calculated walk. The measures for her walk are written again, with the same definitions, so that results can be compared with those of the evolution.

The licence is free to choose. *(proposal)* MIT, so that others can use it easily.

## Order of work, each with its test

1. Connection, policy in Java, PPO. **Test:** it learns to balance a pole, a small built-in task without YARS; gradients of each loss term are checked numerically.
2. Svenja as an experiment, two simulators, changing their number during a run. **Test:** it copies the calculated walk.
3. The window: Task, Method, Learn and Policy for neural networks.
4. MCP.
5. Training Svenja. **Test:** against the calculated walk with the same measures and starts.
6. Episodes, Live and Compare.
7. The table method with its view, then SAC and TD3. **Test:** the pole balancer again.
8. README with Svenja as the example, then publishing.

**When Svenja counts as solved:** slipping below 0.2 of the real speed (now 0.39 to 0.42 with the untrained calculated walk, about 0.60 with evolution), steps of at least 2.2 m, tripod 0.5 to 0.85, feet on the ground more than half of the time, unevenness below 0.1, and it looks right to a person.

## Left to the builder

Names of modules, layout details, formats of the files, and default values that are not named here.
