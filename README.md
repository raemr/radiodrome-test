# radiodrome

ok so i was scrolling instagram and saw this thing about pursuit curves (apparently the fancy word is a *radiodrome*) and thought that's kinda sick, i should just code it. so here we are.

the idea: theres a target moving around, and a pursuer that chases it. the pursuer always steers toward the target, and the path it traces out is the pursuit curve. simple to say, surprisingly fun to watch.

## what it actually does

it simulates a chase and plots it. two panels: the trajectories on the left, and how far apart the two of them are over time on the right (you get to watch the distance drop until the pursuer catches up).

stuff i ended up adding because i couldnt stop:

- **lead pursuit** - the pursuer aims slightly *ahead* of the target instead of right at it, so it cuts the corner. theres also plain **pure pursuit** if you want the classic "always point straight at it" version.
- **brownian target** - the target doesnt just go in a straight line, it wanders around randomly.
- **flee heuristic** - the target actually tries to run *away* from the pursuer now. crank it up enough and it straight up escapes.
- **live mode** - watch the whole thing animate in real time instead of just getting the final picture.

## running it

theres a venv in here with numpy + matplotlib. just:

```bash
.venv/bin/python main.py
```

or watch it live:

```bash
.venv/bin/python main.py --live
```

## knobs

theres a bunch of flags if you wanna mess with it:

```bash
.venv/bin/python main.py --help
```

some fun ones:

- `--pursuer-speed` / `--target-speed` - who's faster
- `--flee-gain` - how hard the target runs away (try `1.5`, it gets away)
- `--brownian-scale` - how much the target wanders
- `--strategy pure` - switch to plain pursuit
- `--seed 42` - pin the randomness so you get the same run again
- `--save out.png` - save the plot instead of popping a window

## tests

theres a few tests (the pure pursuit one checks against the actual closed form capture time, which was a nice sanity check that the physics wasnt made up):

```bash
.venv/bin/python -m pytest
```

thats it. built for fun, no promises lol.
