from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.patheffects as path_effects
from collections import defaultdict
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

# =============================== SETTINGS ===============================
FILE = 'SurfnetCore.gml'  # alternatively 'Surfnet.graphml'
OUTPUT_DIR = Path('qnt_highest_degree_min_resources_results_edge_aware_labels')
SEED = 2026
MONITOR_COUNT = 2 # set to 2, 3, 4, 5, or 6 for SURFnet
RESOURCE_WEIGHT_LINK = 1  # included in the ILP objective
RESOURCE_WEIGHT_AUX = 1
MAX_PATHS_PER_PLACEMENT = 100_000  # safety abort (None disables)
MAX_ENUM_SECONDS_PER_PLACEMENT = 120.0  # safety abort (None disables)
RUN_FIM = True
N_ATTEMPTS_TOTAL = 1_000_000  # common total attempt budget per design
W_TRUE, B_TRUE, GAMMA_TRUE, ETA_TRUE = .94, .97, .006, 1.0
REPEAT_EXTRA_TIME = 1.0
SHOW_NODE_LABELS = True
MAP_LANE_SPACING_PIXELS = 5.5
MAP_LAYOUT_SEED = 2026

# Tight map layout: graph and legend share the same left/right edges.
# The graph is expanded to the entire drawing area (aspect='auto').
FIG_WIDTH = 17.0
GRAPH_HEIGHT = 10.0
LEGEND_ROW_HEIGHT = 0.66  # taller legend rows for enlarged text
BASE_NODE_SIZE = 1600
MONITOR_NODE_SIZE = 1600  # monitors visibly bigger than normal nodes
NODE_LINEWIDTH = 1.8
MONITOR_LINEWIDTH = 2.7
LEGEND_FONTSIZE = 25
NODE_LABEL_FONTSIZE = 20.0
MONITOR_LABEL_FONTSIZE = 20.0
MIN_NODE_LABEL_FONTSIZE = 11.5  # fallback for very crowded locations
LABEL_GAP_PIXELS = 10.0  # clearance from node circles and nearby labels
EDGE_LABEL_CLEARANCE_PIXELS = 4.0  # extra clearance from coloured paths
LABEL_HALO_LINEWIDTH = 1.0  # subtle white text halo, not a blocking rectangle
LEGEND_MONITOR_MARKERSIZE = 16
PADDING_X_FRACTION = 0.03  # necessary for circles/edge labels not to clip
PADDING_Y_BOTTOM = 0.035
PADDING_Y_TOP = 0.065  # room for node names above the top nodes
# ========================================================================


def edge(u, v):
    return frozenset((u, v))


def pathkey(p):
    a = tuple(p)
    b = a[::-1]
    return min((a, b), key=lambda q: tuple(map(str, q)))


def path_edges(p):
    return frozenset(edge(a, b) for a, b in zip(p, p[1:]))


def load_graph(name):
    p = Path(name)
    if not p.exists():
        raise FileNotFoundError(f'{p} does not exist. Set FILE to your .gml/.graphml file.')
    if p.suffix.lower() == '.gml':
        g = nx.Graph(nx.read_gml(p))
    elif p.suffix.lower() == '.graphml':
        g = nx.Graph(nx.read_graphml(p))
    else:
        raise ValueError('Expected .gml or .graphml')
    g.remove_edges_from(nx.selfloop_edges(g))
    if len(g) < 2 or not nx.is_connected(g):
        raise ValueError('Input must be a connected undirected graph with >= 2 nodes.')
    return g


def analyze_structure(g):
    leaves = {v for v in g if g.degree(v) == 1}
    art = set(nx.articulation_points(g))
    bridges = set(map(lambda uv: edge(*uv), nx.bridges(g)))
    blocks = [set(b) for b in nx.biconnected_components(g)]
    leaf_blocks = [b for b in blocks if len(b & art) == 1]
    regions = [b - art for b in leaf_blocks]
    # For a two-node graph, there are no articulation points; both leaves mandatory.
    r = sum(not bool(region & leaves) for region in regions)
    minimum = max(2, len(leaves) + r)
    assert minimum == max(2, len(leaf_blocks)) or len(g) == 2
    return dict(leaves=leaves, articulations=art, bridges=bridges,
                leaf_blocks=leaf_blocks, regions=regions, r=r,
                minimum=minimum)


def eligible_sets(g, m, structure):
    mandatory = structure['leaves']
    if m < len(mandatory):
        return
    remaining = sorted((v for v in g if v not in mandatory), key=str)
    for added in combinations(remaining, m - len(mandatory)):
        M = mandatory | set(added)
        if all(M & region for region in structure['regions']):
            yield frozenset(M)


def valid_paths(g, monitors):
    """All simple paths with distinct monitor endpoints and no internal monitor."""
    start = time.perf_counter()
    paths = set()
    for a, b in combinations(sorted(monitors, key=str), 2):
        sub = g.subgraph(set(g) - (set(monitors) - {a, b}))
        for p in nx.all_simple_paths(sub, a, b):
            paths.add(pathkey(p))
            if MAX_PATHS_PER_PLACEMENT is not None and len(paths) > MAX_PATHS_PER_PLACEMENT:
                raise RuntimeError('Path cap reached: candidate-path enumeration incomplete.')
            if (MAX_ENUM_SECONDS_PER_PLACEMENT is not None and
                    time.perf_counter()-start > MAX_ENUM_SECONDS_PER_PLACEMENT):
                raise RuntimeError('Enumeration time limit reached: candidate-path enumeration incomplete.')
    return sorted(paths, key=lambda p: (len(p), tuple(map(str, p))))


def link_uses(L):
    return 2 * L * (L - 1) + 2


def aux_pairs(L):
    # One additional locally prepared Bell pair for each of L-1 linear probes.
    return L - 1 if L >= 1 else 0


def resource_cost(L):
    return RESOURCE_WEIGHT_LINK * link_uses(L) + RESOURCE_WEIGHT_AUX * aux_pairs(L)


def select_min_resource_paths(paths, edges):
    """Solve the minimum-resource edge-cover ILP for a fixed monitor set.

    Binary x[p] selects a measurement path. Minimize sum(cost[p] * x[p])
    subject to sum(x[p] for p containing edge e) >= 1 for each network edge.
    Only accept solver-certified optimal solutions; no greedy fallback.
    """
    if not paths:
        raise ValueError('No valid measurement paths.')

    edge_index = {e: i for i, e in enumerate(edges)}
    rows, cols = [], []
    cover = []
    for j, p in enumerate(paths):
        covered = path_edges(p)
        cover.append(covered)
        for e in covered:
            rows.append(edge_index[e])
            cols.append(j)

    A = csr_matrix((np.ones(len(rows), dtype=float), (rows, cols)),
                   shape=(len(edges), len(paths)))
    if np.any(np.asarray(A.sum(axis=1)).ravel() == 0):
        raise ValueError('Some network links cannot be covered by candidate paths.')

    costs = np.asarray([resource_cost(len(p) - 1) for p in paths], dtype=float)
    if np.any(costs <= 0):
        raise ValueError("Each path must have strictly positive resource cost.")
    coverage_constraint = LinearConstraint(
        A, lb=np.ones(len(edges)), ub=np.full(len(edges), np.inf))
    answer = milp(c=costs,
                  integrality=np.ones(len(paths)),
                  bounds=Bounds(np.zeros(len(paths)), np.ones(len(paths))),
                  constraints=[coverage_constraint],
                  options={'mip_rel_gap': 0.0})
    if answer.status != 0 or not answer.success or answer.x is None:
        raise RuntimeError('Minimum-resource ILP not certified optimal: '
                           + str(answer.message))

    rounded = np.rint(answer.x).astype(int)
    if not np.all(np.abs(answer.x - rounded) < 1e-5):
        raise RuntimeError('ILP solution was not sufficiently integral.')
    chosen = np.flatnonzero(rounded).tolist()
    if not chosen:
        raise AssertionError('ILP did not select any paths.')
    if set().union(*(cover[i] for i in chosen)) != set(edges):
        raise AssertionError('ILP solution does not cover all network links.')
    for i in chosen:
        others = set().union(*(cover[j] for j in chosen if j != i))
        if cover[i].issubset(others):
            raise AssertionError('An optimal positive-cost solution contains a redundant path.')

    chosen.sort(key=lambda i: (len(paths[i]), tuple(map(str, paths[i]))))
    selected = [paths[i] for i in chosen]
    total_hops = int(sum(len(p) - 1 for p in selected))
    optimum = int(sum(resource_cost(len(p) - 1) for p in selected))
    return dict(count=len(selected), selected=selected,
                candidate_count=len(paths), total_hops=total_hops,
                optimal_resource_cost=optimum)


def highest_degree_placement(g, m, structure, rng):
    """Maximize sum of monitor degrees among structurally eligible m-node sets.

    This selects monitors using degrees alone: no path/resource optimization.
    For tied degree sums, randomly select an eligible monitor set.
    """
    best_score = None
    ties = []
    eligible_count = 0
    for M in eligible_sets(g, m, structure):
        eligible_count += 1
        score = sum(g.degree(v) for v in M)
        if best_score is None or score > best_score:
            best_score = score
            ties = [M]
        elif score == best_score:
            ties.append(M)
    if not ties:
        raise RuntimeError(f'No eligible monitor placements for m={m}')
    return ties[int(rng.integers(len(ties)))], best_score, eligible_count, len(ties)


def run_placement(g, m, structure, edges, rng):
    t0 = time.perf_counter()
    M, degree_score, examined, placement_ties = highest_degree_placement(
        g, m, structure, rng)
    print('Highest-degree monitors:', sorted(map(str, M)),
          'degree sum:', degree_score, flush=True)
    paths = valid_paths(g, M)
    print('Total valid candidate measurement paths:', len(paths), flush=True)
    result = select_min_resource_paths(paths, edges)
    return dict(m=m, monitors=M, **result, degree_score=degree_score,
                eligible_examined=examined,
                optimal_placement_ties=placement_ties,
                elapsed=time.perf_counter()-t0)


def stable_time(text, lo, hi):
    raw = hashlib.sha256(f'{SEED}|{text}'.encode()).digest()[:8]
    u = int.from_bytes(raw,'big') / 2**64
    return lo + (hi-lo)*u


def probe_patterns(L):
    """(name, exponents for L links, L-1 BSMs, per-link transmission counts, Bell?)"""
    if L == 1:
        yield 'C1', [2], [], [2], True
        return
    for r in range(1, L):
        a = [2 if k < r else 0 for k in range(L)]
        b = [2 if j < r-1 else (1 if j == r-1 else 0) for j in range(L-1)]
        yield f'C{r}', a, b, a, True
    yield f'C{L}', [0]*(L-1)+[2], [0]*(L-2)+[1], [0]*(L-1)+[2], True
    for r in range(1, L):
        # L_r uses one extra locally prepared Werner pair at v_r.
        # Its quality b_r and the two BSMs at v_r contribute b_r^3;
        # all other internal nodes contribute one factor b_j.
        b = [3 if j == r-1 else 1 for j in range(L-1)]
        yield f'L{r}', [1]*L, b, [1]*L, False


def evaluate_fim(g, result, edges):
    """Classical FIM for link w, used non-monitor BSM b, and common Gamma.
    Known eta is used to weight successful attempts. One probe repeated in time.
    """
    paths = result['selected']
    internal = sorted({v for p in paths for v in p[1:-1]},key=str)
    eidx = {e:i for i,e in enumerate(edges)}
    bidx = {v:i for i,v in enumerate(internal)}
    nw, nb = len(edges), len(internal)
    rows, times, bell, transmission = [], [], [], []
    for p in paths:
        L = len(p)-1
        for name,a,b,uses,is_bell in probe_patterns(L):
            row = np.zeros(nw+nb+1)
            tr = 0
            for i,(u,v) in enumerate(zip(p,p[1:])):
                row[eidx[edge(u,v)]] += a[i]
                tr += uses[i]
            for j,v in enumerate(p[1:-1]):
                row[nw+bidx[v]] += b[j]
            t = stable_time(f'{p}|{name}|source',.3,.8)
            t += sum(stable_time(f'{v}|memory',.4,1.4)
                     for j,v in enumerate(p[1:-1]) if b[j]>0)
            row[-1] = -t
            rows.append(row); times.append(t); bell.append(is_bell)
            transmission.append(tr)
    # Repeat first probe at different time: same link/BSM exponents, new Gamma derivative
    repeated=rows[0].copy()
    repeated[-1] -= REPEAT_EXTRA_TIME
    rows.append(repeated)
    times.append(times[0]+REPEAT_EXTRA_TIME)
    bell.append(bell[0]);transmission.append(transmission[0])
    exponent=np.vstack(rows)
    nsets=len(rows)
    if not (0 < W_TRUE < 1 and 0 < B_TRUE < 1 and GAMMA_TRUE > 0
            and 0 < ETA_TRUE <= 1 and REPEAT_EXTRA_TIME > 0):
        raise ValueError('Parameters outside assumed physical ranges.')
    base=np.r_[np.full(nw,W_TRUE),np.full(nb,B_TRUE)]
    theta=np.exp(exponent[:,:-1] @ np.log(base) - GAMMA_TRUE*np.asarray(times))
    derivative=np.column_stack((exponent[:,:nw]/W_TRUE,
                                exponent[:,nw:nw+nb]/B_TRUE,
                                exponent[:,-1]))
    scalar=np.where(np.array(bell),
        3/((1+3*theta)*(1-theta)),1/(1-theta**2))
    attempts=N_ATTEMPTS_TOTAL/nsets
    weight=attempts*(ETA_TRUE**np.asarray(transmission))*scalar*theta**2
    J=derivative*np.sqrt(weight)[:,None]
    s=np.linalg.svd(J,compute_uv=False)
    tol=max(J.shape)*np.finfo(float).eps*s[0] if len(s) else 0
    rank=int(np.count_nonzero(s>tol))
    F=J.T@J
    cond=float((s[0]/s[-1])**2) if s.size and s[-1]>0 else np.inf
    # Avoid claiming a trustworthy CRB when ill-conditioned, even if numerical rank full
    avgcrb=np.nan
    avg_bsm_crb=np.nan
    gamma_crb=np.nan
    total_crb=np.nan
    avg_total_crb=np.nan
    if rank==F.shape[0] and cond < 1e12:
        try:
            from scipy.linalg import cho_factor,cho_solve
            fac=cho_factor(F,lower=True,check_finite=True)
            inv=cho_solve(fac,np.eye(len(F)),check_finite=True)
            avgcrb=float(np.trace(inv[:nw,:nw])/nw)
            avg_bsm_crb=(float(np.trace(inv[nw:nw+nb,nw:nw+nb])/nb)
                         if nb > 0 else np.nan)
            gamma_crb=float(inv[-1,-1])
            # Aggregate metrics depend on parameter units/scaling.
            total_crb=float(np.trace(inv))
            avg_total_crb=total_crb/len(F)
        except np.linalg.LinAlgError:
            pass
    return dict(fim_rank=rank,fim_dim=len(F),fim_trace=float(np.trace(F)),
                fim_condition=cond,avg_link_crb=avgcrb,
                avg_bsm_crb=avg_bsm_crb,gamma_crb=gamma_crb,
                total_crb=total_crb,avg_total_crb=avg_total_crb,
                n_bsm_unknown=nb,n_probe_time_settings=nsets)


def node_positions(g):
    # Prefer original geographic/layout positions rather than changing label size.
    pos = {}
    for n,data in g.nodes(data=True):
        val=data.get('pos') or data.get('position')
        if isinstance(val,(list,tuple,np.ndarray)) and len(val)>=2:
            try: pos[n]=(float(val[0]),float(val[1]))
            except (TypeError, ValueError):pass
        elif isinstance(val,str):
            try:
                tokens=val.replace(',',' ').strip('()[]').split()
                pos[n]=(float(tokens[0]),float(tokens[1]))
            except (TypeError, ValueError,IndexError):pass
        elif 'x' in data and 'y' in data:
            try:pos[n]=(float(data['x']),float(data['y']))
            except (TypeError,ValueError):pass
    if len(pos)!=len(g):
        return nx.spring_layout(g,seed=MAP_LAYOUT_SEED,iterations=120)
    return pos


def _segment_intersects_rect(p, q, rect):
    """Liang-Barsky intersection test in display pixels."""
    x0, y0 = p
    x1, y1 = q
    left, bottom, right, top = rect
    dx, dy = x1-x0, y1-y0
    lo, hi = 0.0, 1.0
    for m, n in ((-dx, x0-left), (dx, right-x0),
                 (-dy, y0-bottom), (dy, top-y0)):
        if abs(m) < 1e-12:
            if n < 0:
                return False
            continue
        t = n/m
        if m < 0:
            lo = max(lo, t)
        else:
            hi = min(hi, t)
        if lo > hi:
            return False
    return True


def draw_spaced_labels(ax, pos, monitors, g, paths):
    """Keep 18pt labels away from other labels, node outlines AND drawn paths.

    Candidate positions are evaluated in display pixels. A collision with a
    network/coloured edge is heavily penalized. No white rectangular label
    backgrounds are used, since those would hide node outlines.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    trans = ax.transData
    inv = trans.inverted()
    screen = {n: np.asarray(trans.transform(pos[n]), float) for n in pos}
    axes = ax.get_window_extent(renderer)
    xlo, ylo, xhi, yhi = axes.x0+3, axes.y0+3, axes.x1-3, axes.y1-3
    scale = fig.dpi/72.0
    radius = {
        n: (math.sqrt(MONITOR_NODE_SIZE if n in monitors else BASE_NODE_SIZE)/2
            + (MONITOR_LINEWIDTH if n in monitors else NODE_LINEWIDTH)/2) * scale
        for n in pos
    }
    nodes = list(pos)
    coords = np.array([screen[n] for n in nodes])
    radii = np.array([radius[n] for n in nodes])

    # Include all physical network links (grey) plus coloured measurement-path
    # lanes. This conservative check uses the full line and protects text
    # even where the visible coloured segment is trimmed at a node boundary.
    segments = [(screen[u], screen[v]) for u, v in g.edges()]
    users = defaultdict(list)
    for i, path in enumerate(paths):
        for e in path_edges(path):
            users[e].append(i)
    for i, path in enumerate(paths):
        for u, v in zip(path, path[1:]):
            a, b = sorted((u, v), key=str)
            p, q = screen[a], screen[b]
            d = q-p
            norm = np.linalg.norm(d)
            if norm < 1e-9:
                continue
            offset = (users[edge(u, v)].index(i) -
                      (len(users[edge(u, v)])-1)/2) * MAP_LANE_SPACING_PIXELS
            shift = offset*np.array([-d[1], d[0]])/norm
            segments.append((p+shift, q+shift))

    # Positions crowded with nodes are assigned first.
    priority = sorted(nodes, key=lambda n: (
        -(n in monitors),
        -sum(np.linalg.norm(screen[n]-screen[v]) < 160
             for v in nodes if v != n), str(n)))
    placed = []
    problem_labels = []
    directions = [(0,1),(1,1),(-1,1),(1,0),(-1,0),
                  (0,-1),(1,-1),(-1,-1)]
    # Larger search rings allow the algorithm to move clear of long links.
    rings = [0, 12, 25, 40, 60, 85, 115, 150, 190, 240]

    for node in priority:
        origin = screen[node]
        is_monitor = node in monitors
        desired = MONITOR_LABEL_FONTSIZE if is_monitor else NODE_LABEL_FONTSIZE
        # Preserve requested 18 pt where possible; shrink only as last resort.
        sizes = [float(desired)] + [float(s) for s in
                np.arange(desired-0.5, MIN_NODE_LABEL_FONTSIZE-0.01, -0.5)]
        best = None
        for fontsize in sizes:
            tmp = ax.text(0, 0, str(node), fontsize=fontsize,
                          fontweight='bold' if is_monitor else 'normal',
                          ha='center', va='center')
            bound = tmp.get_window_extent(renderer)
            tmp.remove()
            hw, hh = bound.width/2+1, bound.height/2+1
            for ring in rings:
                for ux, uy in directions:
                    ox = (radius[node]+hw+LABEL_GAP_PIXELS+ring)
                    oy = (radius[node]+hh+LABEL_GAP_PIXELS+ring)
                    if ux and uy:
                        disp = np.array([ux*ox*.73, uy*oy*.73])
                    elif ux:
                        disp = np.array([ux*ox, 0.0])
                    else:
                        disp = np.array([0.0, uy*oy])
                    center = origin + disp
                    center[0] = np.clip(center[0], xlo+hw, xhi-hw)
                    center[1] = np.clip(center[1], ylo+hh, yhi-hh)
                    rect = np.array([center[0]-hw, center[1]-hh,
                                     center[0]+hw, center[1]+hh])
                    # Geometric distance from nodes to label rectangle.
                    closest = np.clip(coords, rect[:2], rect[2:])
                    dist = np.linalg.norm(coords-closest, axis=1)
                    penetration = np.maximum(
                        0.0, radii + LABEL_GAP_PIXELS - dist)
                    node_hit = float(np.sum(penetration**2))
                    label_hit = 0.0
                    for old in placed:
                        ow = max(0.0, min(rect[2], old[2]+LABEL_GAP_PIXELS)
                                 -max(rect[0], old[0]-LABEL_GAP_PIXELS))
                        oh = max(0.0, min(rect[3], old[3]+LABEL_GAP_PIXELS)
                                 -max(rect[1], old[1]-LABEL_GAP_PIXELS))
                        label_hit += ow*oh
                    c = EDGE_LABEL_CLEARANCE_PIXELS
                    expanded = (rect[0]-c, rect[1]-c,
                                rect[2]+c, rect[3]+c)
                    edge_hits = sum(_segment_intersects_rect(p,q,expanded)
                                    for p,q in segments)
                    move = float(np.linalg.norm(center-origin))
                    # Edge crossings are more objectionable than displacement.
                    penalty = (20000*edge_hits + 3000*node_hit +
                               1500*label_hit + .04*move +
                               100*(desired-fontsize))
                    candidate = (penalty, center.copy(), rect.copy(),
                                 fontsize, edge_hits, node_hit, label_hit)
                    if best is None or candidate[0] < best[0]:
                        best = candidate
            # Stop as soon as a clean position exists at original font size.
            if best is not None and best[4] == 0 and best[5] == 0 and best[6] == 0:
                break

        _, center, rect, fontsize, edge_hits, node_hit, label_hit = best
        placed.append(rect)
        xy = inv.transform(center)
        label = ax.text(xy[0], xy[1], str(node), fontsize=fontsize,
                        ha='center', va='center', color='black',
                        fontweight='bold' if is_monitor else 'normal',
                        zorder=7, clip_on=True)
        if LABEL_HALO_LINEWIDTH > 0:
            label.set_path_effects([
                path_effects.withStroke(linewidth=LABEL_HALO_LINEWIDTH,
                                        foreground='white'),
                path_effects.Normal()])
        if edge_hits or node_hit > 1e-6 or label_hit > 1e-6:
            problem_labels.append((str(node), edge_hits))

    if problem_labels:
        print('Labels requiring visual inspection:', problem_labels, flush=True)


def save_map(g, result, output):
    """Render network edge-to-edge, with visible segments trimmed at nodes.

    Unlike an equal-aspect map, this stretches the existing network coordinates
    to occupy the full plot width. Topology and path selections are unchanged.
    The separate legend axis has exactly the same horizontal extent as the map.
    """
    pos = node_positions(g)
    paths = result['selected']
    monitors = set(result['monitors'])
    all_edges = {edge(u, v) for u, v in g.edges()}
    covered = set().union(*(path_edges(p) for p in paths)) if paths else set()
    if covered != all_edges:
        raise AssertionError(f'Map coverage: {len(covered)}/{len(all_edges)}')

    palette = list(plt.get_cmap('tab20').colors)
    colors = [palette[i % len(palette)] for i in range(len(paths))]
    handles = [Line2D([0], [0], color=colors[i], linewidth=4,
                      label=f'Path {i + 1} ({len(p) - 1} hops)')
               for i, p in enumerate(paths)]
    handles.append(Line2D([0], [0], marker='o',
                          markersize=LEGEND_MONITOR_MARKERSIZE,
                          color='none', markerfacecolor="#0bc2f5",
                          markeredgecolor="#0f0e0e", label='Monitor'))
    ncols = min(4, max(2, len(handles)))
    nrows = math.ceil(len(handles) / ncols)
    legend_height = LEGEND_ROW_HEIGHT * nrows + 0.15

    # Zero subplot gap and essentially zero exterior margins.
    fig = plt.figure(figsize=(FIG_WIDTH, GRAPH_HEIGHT + legend_height))
    gs = fig.add_gridspec(
        2, 1,
        height_ratios=[GRAPH_HEIGHT, legend_height],
        left=0.012, right=0.988, top=0.988, bottom=0.012,
        hspace=0.0,
    )
    ax = fig.add_subplot(gs[0])
    legax = fig.add_subplot(gs[1])
    legax.set_axis_off()
    ax.set_axis_off()

    # CRITICAL: preserve relative node order, but stretch the plot to fill its
    # allocated width/height. Equal aspect produced unwanted left/right gaps.
    ax.set_aspect('auto')
    coords = np.asarray(list(pos.values()), dtype=float)
    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    dx = max(float(xmax - xmin), 1e-9)
    dy = max(float(ymax - ymin), 1e-9)
    ax.set_xlim(xmin - PADDING_X_FRACTION * dx,
                xmax + PADDING_X_FRACTION * dx)
    ax.set_ylim(ymin - PADDING_Y_BOTTOM * dy,
                ymax + PADDING_Y_TOP * dy)
    ax.margins(0)
    nx.draw_networkx_edges(g, pos, ax=ax, width=1.1,
                           edge_color='#d1d5db', alpha=0.70)

    # Draw now to establish final screen transforms for path-lane offsets.
    fig.canvas.draw()
    transform = ax.transData
    inverse = transform.inverted()

    # Draw overlapping paths as parallel lanes. Trim each coloured segment
    # at the circular node boundaries, rather than at the node centres.
    # This works for larger marker sizes and protects crowded nodes such
    # as Groningen 1 and Groningen 2 when BASE_NODE_SIZE is increased.
    users = defaultdict(list)
    for i, path in enumerate(paths):
        for e in path_edges(path):
            users[e].append(i)

    px_per_pt = fig.dpi / 72.0
    def visible_marker_radius(node):
        is_monitor = node in monitors
        size = MONITOR_NODE_SIZE if is_monitor else BASE_NODE_SIZE
        linewidth = MONITOR_LINEWIDTH if is_monitor else NODE_LINEWIDTH
        # Scatter node_size is marker area in points squared. For the
        # circular marker, the diameter is sqrt(size) points.
        return (math.sqrt(size) / 2.0 + linewidth / 2.0) * px_per_pt + 1.5

    for i, path in enumerate(paths):
        segments = []
        for u, v in zip(path, path[1:]):
            sharing = users[edge(u, v)]
            lane = sharing.index(i) - (len(sharing) - 1) / 2.0
            a, b = sorted((u, v), key=str)
            a_xy = np.asarray(transform.transform(pos[a]), dtype=float)
            b_xy = np.asarray(transform.transform(pos[b]), dtype=float)
            delta = b_xy - a_xy
            distance = float(np.hypot(*delta))
            if distance < 1e-9:
                continue
            direction = delta / distance
            normal = np.array([-direction[1], direction[0]])
            lane_offset = MAP_LANE_SPACING_PIXELS * lane
            shift = lane_offset * normal

            # A parallel path intersects a circular marker at a distance
            # sqrt(radius^2 - offset^2) along the link direction.
            # When it lies entirely outside that marker, no trim is needed.
            r_a = visible_marker_radius(a)
            r_b = visible_marker_radius(b)
            trim_a = math.sqrt(max(0.0, r_a**2 - lane_offset**2))
            trim_b = math.sqrt(max(0.0, r_b**2 - lane_offset**2))
            if trim_a + trim_b >= distance:
                # Two very large neighbouring node markers meet; there is
                # no visible segment remaining between their outlines.
                continue
            screen_segment = np.vstack((a_xy + shift + direction * trim_a,
                                        b_xy + shift - direction * trim_b))
            segments.append(inverse.transform(screen_segment))
        if segments:
            ax.add_collection(LineCollection(
                segments, colors=[colors[i]], linewidths=2.75,
                alpha=0.98, zorder=3, capstyle='butt'))

    nonmonitors = [v for v in g if v not in monitors]
    # Draw node markers IN FRONT of the coloured measurement paths.
    # NetworkX node collections have default zorder=2, but the coloured
    # path segments use zorder=3. Without this override the paths pass
    # visibly through node interiors (e.g. Groningen 1 / Groningen 2).
    node_artist = nx.draw_networkx_nodes(
        g, pos, nodelist=nonmonitors, ax=ax,
        node_color='white', edgecolors="#0B0B0B",
        node_size=BASE_NODE_SIZE,
        linewidths=NODE_LINEWIDTH)
    node_artist.set_zorder(5)
    monitor_artist = nx.draw_networkx_nodes(
        g, pos, nodelist=sorted(monitors, key=str), ax=ax,
        node_color="#0bcaf5", edgecolors="#0c0c0c",
        node_size=MONITOR_NODE_SIZE,
        linewidths=MONITOR_LINEWIDTH)
    monitor_artist.set_zorder(5)

    if SHOW_NODE_LABELS:
        draw_spaced_labels(ax, pos, monitors, g, paths)

    # Full-width legend, placed flush against the map with no empty row below.
    legax.legend(handles=handles, loc='center',
                 bbox_to_anchor=(0, 0, 1, 1), mode='expand',
                 ncol=ncols, frameon=False,
                 fontsize=LEGEND_FONTSIZE, borderaxespad=0,
                 handletextpad=0.5, columnspacing=1.0, labelspacing=0.35)

    # Almost no outside whitespace; PDF is best for LaTeX.
    fig.savefig(output, dpi=220, bbox_inches='tight', pad_inches=0.015)
    fig.savefig(output.with_suffix('.pdf'),
                bbox_inches='tight', pad_inches=0.015)
    plt.close(fig)


def write_csv(path,rows):
    if not rows:return
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def main():
    rng=np.random.default_rng(SEED)
    g=load_graph(FILE)
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    structure=analyze_structure(g)
    edges=sorted((edge(u,v) for u,v in g.edges()),
                 key=lambda e:tuple(sorted(map(str,e))))
    mmin=structure['minimum']
    print('Graph:',len(g),'nodes,',len(edges),'links')
    print('Leaves:',len(structure['leaves']),'leaf blocks:',len(structure['leaf_blocks']),
          'additional leaf-block monitors:',structure['r'])
    print('Algorithm 1: minimum monitors =',mmin,flush=True)
    if not (mmin <= MONITOR_COUNT <= len(g)):
        raise ValueError(f'MONITOR_COUNT must be in [{mmin}, {len(g)}].')
    counts=[MONITOR_COUNT]
    summaries=[];pathrows=[];proberows=[]
    for m in counts:
        print(f'\nAlgorithm 2: highest-degree placement with {m} monitors...',flush=True)
        sol=run_placement(g,m,structure,edges,rng)
        selected=sol['selected']
        # One extra time-separated direct cyclic setting costs two link uses.
        # This is constant across designs and must not affect ILP selection.
        repeated_cyclic_link_uses = 2
        lu_paths=sum(link_uses(len(p)-1) for p in selected)
        lu=lu_paths + repeated_cyclic_link_uses
        aux=sum(aux_pairs(len(p)-1) for p in selected)
        metrics=dict(monitors=m,placement=';'.join(sorted(map(str,sol['monitors']))),
                      degree_sum=sol['degree_score'], candidate_paths=sol['candidate_count'],
                     optimal_resource_cost=sol['optimal_resource_cost']
                                           + RESOURCE_WEIGHT_LINK*repeated_cyclic_link_uses,
                     link_coverage=f'{len(set().union(*(path_edges(p) for p in selected)))}/{len(edges)}',
                     measurement_paths=len(selected),max_hops=max(len(p)-1 for p in selected),
                     total_hops=sum(len(p)-1 for p in selected),link_uses=lu,
                     auxiliary_pairs=aux,resource_cost=RESOURCE_WEIGHT_LINK*lu+RESOURCE_WEIGHT_AUX*aux,
                     cyclic_probes=sum(len(p)-1 for p in selected),
                     linear_probes=sum(max(0,len(p)-2) for p in selected),
                     eligible_placements=sol['eligible_examined'],
                     optimal_placement_ties=sol['optimal_placement_ties'],
                     runtime_seconds=round(sol['elapsed'],2))
        if RUN_FIM:metrics.update(evaluate_fim(g,sol,edges))
        summaries.append(metrics)
        for i,p in enumerate(selected,1):
            L=len(p)-1
            pathrows.append(dict(monitors=m,path_id=i,path=' -> '.join(map(str,p)),
                            hops=L,link_uses=link_uses(L),auxiliary_pairs=aux_pairs(L),
                            resource_cost=resource_cost(L),cyclic_probes=L,linear_probes=L-1))
            for name,a,b,uses,bell in probe_patterns(L):
                proberows.append(dict(monitors=m,path_id=i,probe=name,
                     measurement='Bell' if bell else 'Z',link_exponents=json.dumps(a),
                     bsm_exponents=json.dumps(b),link_use_exponents=json.dumps(uses)))
        print('Selected placement:',sorted(map(str,sol['monitors'])))
        print('ILP status: certified optimal selected-path resource cost =',
              sol['optimal_resource_cost'])
        print('Additional time-separated C1 uses:', repeated_cyclic_link_uses)
        print('Coverage:',metrics['link_coverage'],'selected paths:',len(selected),
              'link uses:',lu,'aux pairs:',aux,'optimal resource cost:',metrics['resource_cost'])
        if RUN_FIM:
            print('FIM rank:',f"{metrics['fim_rank']}/{metrics['fim_dim']}",
                  'avg link CRB:',metrics['avg_link_crb'])
            print('Average BSM CRB:',metrics['avg_bsm_crb'])
            print('Decoherence rate CRB:',metrics['gamma_crb'])
            print('Total CRB (trace of inverse FIM):',metrics['total_crb'])
            print('Average total CRB:',metrics['avg_total_crb'])
        save_map(g,sol,OUTPUT_DIR/f'network_m{m}.png')
    # write_csv(OUTPUT_DIR/'comparison.csv',summaries)
    write_csv(OUTPUT_DIR / f'comparison_m{MONITOR_COUNT}.csv', summaries)
    write_csv(OUTPUT_DIR/'selected_measurement_paths.csv',pathrows)
    write_csv(OUTPUT_DIR/'assigned_qnt_probes.csv',proberows)
    print('\nSaved:',OUTPUT_DIR.resolve())


if __name__=='__main__':
    main()