# Tutorial: from nothing to walking

Svenja is a simulated ant with six legs and 24 joints. In this tutorial her neural network begins with random numbers, and she learns a natural walk in four lessons. You need the simulator [YARS](https://github.com/kzahedi/YARS), see "Svenja" in the [README](../README.md).

![Svenja after the fourth lesson](pictures/walk.gif)

This video (1:50) shows how she walks after each lesson, in real time, next to her network, her feet on the ground and the reward:

[![Video: a simulated ant learns to walk](pictures/youtube.jpg)](https://www.youtube.com/watch?v=1NK4QrECPfg)

## Why lessons?

The obvious way is to reward walking from the start. We tried that, and Svenja found a poor solution: she stretched her hind legs, dragged them behind her and shuffled along. That already brings some reward, and no cost that we added later got her out of it again.

So she first learns something simpler that a good walk is made of, and only then the walk itself. Each lesson is a run of its own. It begins with the network of the lesson before and has other rewards:

| Lesson | What is rewarded | What costs something | Updates |
|---|---|---|---|
| 1 | staying upright, stepping on the spot in rhythm | falling, jerky joints, joints at their stops | 211 |
| 2 | also walking forward in this rhythm | also sliding, dragged or very high feet, a body that rocks, swings or rolls, leaving the course | 500 |
| 3 | no longer the stepping on the spot | the same | 300 |
| 4 | the same | sliding feet cost much more | 800 |

One update means that the network is changed after 8,000 decisions, which are 160 seconds of practice. All four lessons together are 1,811 updates, about 80 hours of practice for the ant. With three simulators on an Apple M4 that took about an hour and twenty minutes.

## What she is given

"From nothing" is true for the network, but not for everything around it. Svenja gets a clock that tells her where in the rhythm she is, a reward for stepping in just this rhythm (three legs at a time, the middle foot a little earlier), and a sensible pose at the start of each attempt. Left and right share their weights, because she is her own mirror image.

## Do it yourself

[examples/svenja_lessons.py](../examples/svenja_lessons.py) has all the settings. From the folder of POLAR:

```sh
.venv/bin/python examples/svenja_lessons.py 1
```

Open the window with `.venv/bin/polar` and watch her in the tab Learn. When the lesson has finished, begin the next one with `2`, then `3` and `4`. The runs are called `svenja-lesson-1` to `svenja-lesson-4`, so they stand together in the list.

You can do the same by hand: "New run", choose the policy to begin with, and change the rewards. Besides the rewards only three settings differ from the usual ones. `pretrain_steps` is 0 in the first lesson, otherwise she would begin by copying a calculated walk. `spread_lowest` is 0.015 instead of 0.05, so that she can become precise. And the loss term `entropy` is 0, so that nothing pays for staying random.

## What to look for

![The Learn tab during the second lesson](pictures/learn.png)

Every 50 updates a run tests its policy without exploration, five attempts of 20 seconds each. These were the last tests of the lessons:

| | Lesson 1 | Lesson 2 | Lesson 3 | Lesson 4 | Real ants |
|---|---|---|---|---|---|
| Attempts to the end | 5 of 5 | 5 of 5 | 5 of 5 | 5 of 5 | |
| Speed | 0.02 m/s | 0.53 m/s | 0.53 m/s | 0.51 m/s | |
| Step length | 0.1 m | 2.3 m | 2.3 m | 2.2 m | |
| Slipping, for each metre walked | – | 12 cm | 10 cm | 6 cm | |
| The same for the hind feet | – | 19 cm | 17 cm | 7 cm | |
| Tripod rhythm | 0.65 | 0.80 | 0.80 | 0.77 | 0.5 to 0.85 |
| Middle foot on the ground | | 64 % | | 64 % | 66 % |
| Front foot on the ground | | 59 % | | 59 % | 59 % |
| Hind foot on the ground | | 56 % | | 51 % | 57 % |

Svenja is about 3 m long, like a small car, so her steps are long. The times of real ants are from Wahl and others (2015). We measured with a YARS that takes the contacts of the feet a little more exactly than the public one. There the same network walks nearly the same: its steps are 1 % shorter, and its feet slip 4 % more.

- **Lesson 1:** at first she falls in every attempt. From update 50 on she stands and lifts her feet in time. That she doesn't get anywhere is right.
- **Lesson 2:** within 50 updates the steps begin to carry her forward. Speed and step length grow first, then the feet slip less and less.
- **Lesson 3:** nothing should get worse. The help is gone, and she walks just as well.
- **Lesson 4:** the hind feet have the most to learn. This high price for sliding would have got in the way earlier, because who doesn't move doesn't slide either. The price now: she lifts the hind feet a little too early, so they are on the ground for a shorter time than those of a real ant.

If a lesson doesn't reach this, begin it again with another `seed` in the program. We did all four lessons with three different seeds, and they worked each time, but the walks were not all equally like that of an ant.

## Look into it

- **Policy** shows the network. Click a neuron to see what it listens to.
- **Episodes** shows each recorded attempt step by step, with the feet on the ground.
- **Live** lets her walk while you watch the neurons, switch off a sensor or hold a value.

![The Policy tab: the network after the fourth lesson](pictures/policy.png)

![The Episodes tab: one attempt in the fourth lesson, with its rewards and the feet on the ground](pictures/episodes.png)

## Make a video

Because each run went on from the one before, POLAR can treat them as one long learning. Choose "svenja-lesson, all runs" in the tab Video, click "Suggest parts" and write your own captions. The updates are counted from the very first one.

![The Video tab with the learning curve of all four lessons](pictures/video.png)

The same in the terminal:

```sh
.venv/bin/polar video svenja-lesson --views low side top --title "Svenja learns to walk"
```
