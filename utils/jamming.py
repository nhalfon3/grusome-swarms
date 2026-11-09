"""
Communication jamming for MAGAT.

BACKGROUND - how robots "talk" in this codebase
------------------------------------------------
Every timestep the code builds an N x N matrix called the GSO
(Graph Shift Operator), where N is the number of robots.

    GSO[i, j] != 0   ->  robot i and robot j are within communication range
                         and can exchange messages this step
    GSO[i, j] == 0   ->  they cannot hear each other

The graph attention network (GAT) inside the model only passes messages
along the non-zero entries. So if we zero out entries of the GSO, those
robots simply stop receiving each other's messages. That is what
"jamming" means here.

Example with 3 robots, where robot 0 can talk to robots 1 and 2,
but robots 1 and 2 are too far apart to talk:

            robot 0  robot 1  robot 2
    robot 0 [  0       1        1   ]
    robot 1 [  1       0        0   ]
    robot 2 [  1       0        0   ]

(The diagonal is always 0: a robot does not "message itself" through
the graph; its own features are handled separately by the model.)

JAMMING MODES (chosen with --jam_mode)
--------------------------------------
    none    no jamming (default, original behaviour)
    link    every robot-to-robot link fails independently with
            probability --jam_prob (like random packet loss)
    robot   every robot is completely silenced (cannot send or receive)
            with probability --jam_prob (like a radio failing)
    zone    robots standing inside a jamming zone cannot send or receive
            (like a physical jammer placed on the map).
            Zones come from --jam_zones "x,y,r;x,y,r" (grid cells), or,
            if that is empty, --jam_num_zones random zones of radius
            --jam_zone_radius.

WHY WE RE-NORMALISE
-------------------
The GSO the repo produces is not just 0s and 1s: it is scaled
("normalised") so its largest eigenvalue is 1. The model was trained
on matrices in that format. After deleting links the old scaling is
wrong, so we redo the scaling exactly the way new_simulator.py does.
That way the model always receives a matrix in the format it expects.
"""
import numpy as np

# Anything smaller than this is treated as zero. Floating-point maths can
# leave tiny values like 1e-17 where there should be an exact 0.
ZERO_TOL = 1e-9


# ---------------------------------------------------------------------------
# Command-line options
# ---------------------------------------------------------------------------

def add_jamming_args(arg_parser):
    """
    Register the jamming options on the command line.
    Called from main.py and main_test.py, so both training and testing
    accept the same --jam_* flags.
    """
    # Which kind of jamming to apply (see the list at the top of the file).
    arg_parser.add_argument('--jam_mode', type=str, default='none',
                            choices=['none', 'link', 'robot', 'zone'])
    # Probability (0.0 to 1.0) used by the 'link' and 'robot' modes.
    # e.g. 0.3 = each link (or robot) has a 30% chance of being jammed per step.
    arg_parser.add_argument('--jam_prob', type=float, default=0.0)
    # Fixed jamming zones for 'zone' mode, as "x,y,radius" separated by ';'.
    # e.g. "5,5,3;15,10,2" = two zones. Leave empty to use random zones.
    arg_parser.add_argument('--jam_zones', type=str, default='')
    # How many random zones to place when --jam_zones is empty.
    arg_parser.add_argument('--jam_num_zones', type=int, default=1)
    # Radius (in grid cells) of each random zone.
    arg_parser.add_argument('--jam_zone_radius', type=float, default=3.0)
    # By default jamming is only applied when testing. Add this flag to
    # also jam while training, which teaches the model to cope with it.
    arg_parser.add_argument('--jam_train', action='store_true', default=False,
                            help='also jam during training (robust training)')
    # Optional random seed so a jammed test run can be repeated exactly.
    arg_parser.add_argument('--jam_seed', type=int, default=None)


def copy_jamming_config(config, args):
    """
    Copy the --jam_* values from the parsed command line onto the config
    object. The rest of the repo reads settings from `config`, not `args`
    (see utils/config.py), so this makes them visible everywhere.
    """
    for k in ['jam_mode', 'jam_prob', 'jam_zones', 'jam_num_zones',
              'jam_zone_radius', 'jam_train', 'jam_seed']:
        setattr(config, k, getattr(args, k))


def jamming_enabled(config, training=False):
    """
    Decide whether jamming should be applied right now.

    training=False (testing):  jam whenever a jam_mode is set.
    training=True  (training): jam only if --jam_train was also given.

    getattr(..., default) is used so older configs without the jam_*
    fields still work and simply behave as "no jamming".
    """
    mode = getattr(config, 'jam_mode', 'none')
    if mode == 'none':
        return False
    if training:
        return bool(getattr(config, 'jam_train', False))
    return True


# ---------------------------------------------------------------------------
# Jamming zones
# ---------------------------------------------------------------------------

def parse_zones(zone_str):
    """
    Turn the --jam_zones text into a list of (x, y, radius) tuples.

        "5,5,3;15,10,2"  ->  [(5.0, 5.0, 3.0), (15.0, 10.0, 2.0)]
        ""               ->  []   (meaning: no fixed zones given)
    """
    zones = []
    for z in zone_str.split(';'):      # one entry per zone
        z = z.strip()
        if z:                          # skip empty pieces, e.g. a trailing ';'
            x, y, r = (float(v) for v in z.split(','))
            zones.append((x, y, r))
    return zones


def sample_zones(config, rng):
    """
    Return the jamming zones to use.

    If the user gave fixed zones with --jam_zones, use those.
    Otherwise place --jam_num_zones zones at random positions on the map
    (map size comes from map_w / map_h in the config), each with radius
    --jam_zone_radius.

    In testing, the simulator calls this once at the start of each
    episode, so the zones stay put while the robots move. In training,
    each sample gets fresh random zones, which gives the model more variety.
    """
    fixed = parse_zones(getattr(config, 'jam_zones', ''))
    if fixed:
        return fixed
    w, h = config.map_w, config.map_h
    return [(rng.uniform(0, w), rng.uniform(0, h), config.jam_zone_radius)
            for _ in range(config.jam_num_zones)]


# ---------------------------------------------------------------------------
# Normalisation (copied from new_simulator.py so the format matches)
# ---------------------------------------------------------------------------

def normalize_adjacency(W, symmetric_norm):
    """
    Rescale a 0/1 link matrix W the same way the repo does, so the model
    receives a GSO in the format it was trained on.

    Step 1 (only if --symmetric_norm is on):
        Divide each link by sqrt(degree_i * degree_j), where degree is the
        number of neighbours a robot has. This stops robots with many
        neighbours from receiving much "louder" combined messages.
    Step 2 (always):
        Divide the whole matrix by its largest eigenvalue, so repeated
        message passing does not blow values up.
    """
    W = W.copy()                       # never modify the caller's matrix

    # If every link was jammed there is nothing to scale (and dividing by
    # an eigenvalue of 0 would crash), so return the all-zero matrix.
    if not np.any(W):
        return W

    if symmetric_norm:
        deg = np.sum(W, axis=1)        # number of neighbours per robot
        # Robots with no neighbours would cause a divide-by-zero.
        # Temporarily set their degree to 1, then zero them out afterwards.
        zero_deg = np.nonzero(np.abs(deg) < ZERO_TOL)[0]
        deg[zero_deg] = 1.
        inv_sqrt = np.sqrt(1. / deg)   # 1 / sqrt(degree)
        inv_sqrt[zero_deg] = 0.
        D = np.diag(inv_sqrt)
        W = D @ W @ D                  # W[i,j] / sqrt(deg_i * deg_j)

    # Largest eigenvalue. eigvalsh is faster and more accurate but only
    # works on symmetric matrices, so check first.
    is_sym = np.allclose(W, W.T)
    eig = np.linalg.eigvalsh(W) if is_sym else np.linalg.eigvals(W)
    max_eig = np.max(np.real(eig))
    if max_eig > ZERO_TOL:             # guard against dividing by ~0
        W = W / max_eig
    return W


# ---------------------------------------------------------------------------
# The main function: apply jamming to one timestep's GSO
# ---------------------------------------------------------------------------

def jam_gso(gso, config, rng, positions=None, zones=None):
    """
    Apply jamming to the communication graph for ONE timestep.

    Args:
        gso:       N x N numpy array, the normalised GSO the repo produced.
        config:    the repo's config object (holds the --jam_* settings).
        rng:       a numpy random generator (np.random.default_rng()),
                   used for all the random choices below.
        positions: N x 2 array of robot (x, y) grid positions.
                   Only needed for 'zone' mode.
        zones:     list of (x, y, radius). If None, zones are chosen by
                   sample_zones(). The simulator passes the same zones
                   every step so they stay fixed for a whole episode.

    Returns:
        (jammed_gso, jammed_robots)
        jammed_gso:    N x N numpy array, same format as the input GSO.
        jammed_robots: length-N True/False array, True for robots that
                       were fully silenced this step ('robot' and 'zone'
                       modes). Handy for logging or visualising.
    """
    mode = config.jam_mode
    gso = np.asarray(gso, dtype=np.float64)
    N = gso.shape[-1]                  # number of robots

    # The incoming GSO is already scaled (values like 0.37, not 1).
    # Convert it back to plain 0/1 links: 1 = can talk, 0 = cannot.
    A = (np.abs(gso) > ZERO_TOL).astype(np.float64)

    # Tracks which robots are completely cut off. Starts as "nobody".
    jammed_robots = np.zeros(N, dtype=bool)

    if mode == 'link':
        # Roll a random number for every pair of robots. Pairs that roll
        # below jam_prob lose their link.
        fail = rng.random((N, N)) < config.jam_prob
        # The matrix has two entries per pair: [i, j] and [j, i].
        # Keep only the upper triangle (i < j) so each pair is rolled once,
        # then mirror it so the link fails in BOTH directions.
        # (A real jammer blocks the channel, not just one direction.)
        fail = np.triu(fail, 1)
        fail = fail | fail.T
        A[fail] = 0.                   # cut the failed links

    elif mode == 'robot':
        # Roll once per robot. Robots that roll below jam_prob are silenced.
        # The actual cutting happens below, shared with 'zone' mode.
        jammed_robots = rng.random(N) < config.jam_prob

    elif mode == 'zone':
        if positions is None:
            raise ValueError("jam_mode='zone' needs robot positions")
        if zones is None:
            zones = sample_zones(config, rng)
        pos = np.asarray(positions, dtype=np.float64).reshape(N, 2)
        # For each zone, measure every robot's straight-line distance to
        # the zone centre. Robots within the radius are jammed.
        # |= means "jammed if inside ANY zone".
        for (x, y, r) in zones:
            d = np.sqrt((pos[:, 0] - x) ** 2 + (pos[:, 1] - y) ** 2)
            jammed_robots |= d <= r

    # Silence the jammed robots: zero their row (they receive nothing)
    # and their column (nobody receives from them).
    # In 'link' mode jammed_robots is all False, so this does nothing.
    A[jammed_robots, :] = 0.
    A[:, jammed_robots] = 0.
    # Make sure no robot is linked to itself.
    np.fill_diagonal(A, 0.)

    # Re-scale the remaining links into the format the model expects.
    return normalize_adjacency(A, getattr(config, 'symmetric_norm', False)), jammed_robots