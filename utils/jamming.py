"""
Communication jamming for MAGAT.
                       -=[o]=-
                      ·       ·
              -=[o]=-           -=[o]=-
             ·                         ·
     -=[o]=-                             -=[o]=-

   ██████  ███████  ██    ██
  ██       ██    ██ ██    ██
  ██   ███ ███████  ██    ██  ▄▀▀▀ ▄▀▀▄ █▀▄▀▄ ▄▀▀▄
  ██    ██ ██   ██  ██    ██   ▀▀▄ █  █ █ █ █ █▀▀▀
   ██████  ██    ██  ██████   ▀▀▀   ▀▀  ▀ ▀ ▀  ▀▀▀
"""
import numpy as np

ZERO_TOL = 1e-9 # set anything less than this to zero 


# ---------------------------------------------------------------------------
# Command-line options
# ---------------------------------------------------------------------------

def add_jamming_args(arg_parser):
    # Set up the Jamming arguments for the command line parser. These are copied into the config object by copy_jamming_config() so the rest of the repo can read them.
    arg_parser.add_argument('--jam_mode', type=str, default='none', choices=['none', 'link', 'robot', 'zone'])
    arg_parser.add_argument('--jam_prob', type=float, default=0.0)
    arg_parser.add_argument('--jam_zones', type=str, default='')
    arg_parser.add_argument('--jam_num_zones', type=int, default=1)
    arg_parser.add_argument('--jam_zone_radius', type=float, default=3.0)
    arg_parser.add_argument('--jam_zone_prob', type=float, default=1.0,
                            help="zone mode: chance, each step, that a robot inside a zone is cut off "
                                 "(each robot rolls separately). 1.0 = always cut off while inside")
    arg_parser.add_argument('--jam_train', action='store_true', default=False, help='also jam during training (robust training)')
    arg_parser.add_argument('--jam_seed', type=int, default=None)


def copy_jamming_config(config, args):
    # Copy the jamming-related command-line arguments into the config object so the rest of the repo can read them
    for k in ['jam_mode', 'jam_prob', 'jam_zones', 'jam_num_zones', 'jam_zone_radius', 'jam_zone_prob',
              'jam_train', 'jam_seed']:
        setattr(config, k, getattr(args, k))


def jamming_enabled(config, training=False):
    # Return True if jamming is enabled for this run. In training, only return True if --jam_train was also given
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
    # Create list of jam zones (x, y, radius)
    zones = []
    for z in zone_str.split(';'):      
        z = z.strip()
        if z:                          
            x, y, r = (float(v) for v in z.split(','))
            zones.append((x, y, r))
    return zones


def sample_zones(config, rng):
    # Return the jamming zones to use. If this is used for training randomize the jamming zones to give the model variety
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
    W = W.copy()                      
    # If every link was jammed there is nothing to scale (and dividing by
    # an eigenvalue of 0 would crash), so return the all-zero matrix.
    if not np.any(W):
        return W
    if symmetric_norm:
        deg = np.sum(W, axis=1)        
        zero_deg = np.nonzero(np.abs(deg) < ZERO_TOL)[0]
        deg[zero_deg] = 1.
        inv_sqrt = np.sqrt(1. / deg)   
        inv_sqrt[zero_deg] = 0.
        D = np.diag(inv_sqrt)
        W = D @ W @ D                
    is_sym = np.allclose(W, W.T)
    eig = np.linalg.eigvalsh(W) if is_sym else np.linalg.eigvals(W)
    max_eig = np.max(np.real(eig))
    if max_eig > ZERO_TOL:             
        W = W / max_eig
    return W


# ---------------------------------------------------------------------------
# The main function: apply jamming to one timestep's GSO
# ---------------------------------------------------------------------------

def jam_gso(gso, config, rng, positions=None, zones=None):
    mode = config.jam_mode
    gso = np.asarray(gso, dtype=np.float64)
    N = gso.shape[-1]                  
    A = (np.abs(gso) > ZERO_TOL).astype(np.float64)
    jammed_robots = np.zeros(N, dtype=bool)
    if mode == 'link':
        # Roll a random number for every pair of robots. Pairs that roll
        # below jam_prob lose their link.
        fail = rng.random((N, N)) < config.jam_prob
        fail = np.triu(fail, 1)
        fail = fail | fail.T
        A[fail] = 0.                 
    elif mode == 'robot':
        # Roll once per robot. Robots that roll below jam_prob are silenced
        # The actual cutting happens below, shared with 'zone' mode
        jammed_robots = rng.random(N) < config.jam_prob
    elif mode == 'zone':
        if positions is None:
            raise ValueError("jam_mode='zone' needs robot positions")
        if zones is None:
            zones = sample_zones(config, rng)
        pos = np.asarray(positions, dtype=np.float64).reshape(N, 2)
        # For each zone, measure every robot's straight-line distance to
        # the zone centre. Robots within the radius are jammed
        for (x, y, r) in zones:
            d = np.sqrt((pos[:, 0] - x) ** 2 + (pos[:, 1] - y) ** 2)
            jammed_robots |= d <= r
        zone_prob = float(getattr(config, 'jam_zone_prob', 1.0))
        if zone_prob < 1.0:
            jammed_robots &= rng.random(N) < zone_prob
    A[jammed_robots, :] = 0.
    A[:, jammed_robots] = 0.
    np.fill_diagonal(A, 0.)
    # Re-scale the remaining links into the format the model expects
    return normalize_adjacency(A, getattr(config, 'symmetric_norm', False)), jammed_robots