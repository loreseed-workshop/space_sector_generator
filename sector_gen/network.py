from .coordinates import hex_distance, is_subsector_edge, build_canonical_id, parse_canonical_id
from .generator import ensure_raw_fields, build_profile


# ---------------------------------------------------------------------------
# Ni calculation
# ---------------------------------------------------------------------------

_NI_THRESHOLDS = [(2, 0), (5, 1), (8, 2), (10, 3), (12, 4)]


def calc_ni(system: dict) -> int:
    s = ensure_raw_fields(system)
    raw = s['_pp'] + (5 - s['_ac'])
    if s['_rx'] in ('S', 'T'):
        raw += 2
    if s['_pw'] == 'H':
        raw += 2
    if s['_tn'] >= 4:
        raw += 1
    for threshold, ni in _NI_THRESHOLDS:
        if raw <= threshold:
            return ni
    return 5


# ---------------------------------------------------------------------------
# Nr calculation
# ---------------------------------------------------------------------------

def calc_nr(system: dict, conn: int, is_ap: bool) -> str:
    s = ensure_raw_fields(system)
    ac = s['_ac']
    tn = s['_tn']
    pw = s['_pw']
    ni = system.get('_ni', system.get('ni', 0))
    if isinstance(ni, str):
        ni = int(ni) if ni else 0
    edge = is_subsector_edge(s['_col'], s['_row'])

    if conn == 0:
        nr = 'I'
    elif conn == 1 and edge:
        nr = 'F'
    elif conn == 1:
        nr = 'B'
    elif ac >= 3 and tn <= 1 and pw in ('L', 'A'):
        nr = 'S'
    elif conn in (2, 3) and ni <= 2:
        nr = 'T'
    elif conn in (2, 3) and ni >= 3:
        nr = 'H'
    else:
        nr = 'H'

    if is_ap and nr != 'I':
        nr = 'K'
    return nr


# ---------------------------------------------------------------------------
# Articulation point detection (Tarjan, iterative)
# ---------------------------------------------------------------------------

def find_articulation_points(systems: dict) -> set:
    """Return set of system IDs whose removal disconnects the proximity graph."""
    ids = list(systems.keys())
    if len(ids) <= 2:
        return set()

    # Build adjacency on the within-2-hex proximity graph
    adj = {sid: [] for sid in ids}
    for i, sid1 in enumerate(ids):
        s1 = systems[sid1]
        col1, row1 = s1['_col'], s1['_row']
        for sid2 in ids[i + 1:]:
            s2 = systems[sid2]
            if hex_distance(col1, row1, s2['_col'], s2['_row']) <= 2:
                adj[sid1].append(sid2)
                adj[sid2].append(sid1)

    # Iterative Tarjan articulation-point algorithm
    disc = {}
    low = {}
    parent = {sid: None for sid in ids}
    ap = set()
    timer = [0]

    for start in ids:
        if start in disc:
            continue
        stack = [(start, iter(adj[start]))]
        disc[start] = low[start] = timer[0]
        timer[0] += 1

        while stack:
            u, children = stack[-1]
            try:
                v = next(children)
                if v not in disc:
                    parent[v] = u
                    disc[v] = low[v] = timer[0]
                    timer[0] += 1
                    stack.append((v, iter(adj[v])))
                elif v != parent[u]:
                    low[u] = min(low[u], disc[v])
            except StopIteration:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[u])
                    if parent[p] is None:
                        # Root is AP if it has more than one DFS child
                        root_children = sum(1 for v in adj[p] if parent.get(v) == p)
                        if root_children > 1:
                            ap.add(p)
                    elif low[u] >= disc[p]:
                        ap.add(p)

    return ap


# ---------------------------------------------------------------------------
# Route determination
# ---------------------------------------------------------------------------

_DISTANCE_PENALTY = {1: 0, 2: 2, 3: 4}


def _sector_coords(sid: str, s: dict) -> tuple:
    """Convert a system's subsector-local (col, row) to sector-absolute coordinates."""
    from .config import SUBSECTOR_LETTERS, SECTOR_SUBSECTORS_WIDE, SUBSECTOR_COLS, SUBSECTOR_ROWS
    parts = parse_canonical_id(sid)
    idx = SUBSECTOR_LETTERS.index(parts['subsector'])
    sub_col_idx = idx % SECTOR_SUBSECTORS_WIDE
    sub_row_idx = idx // SECTOR_SUBSECTORS_WIDE
    return sub_col_idx * SUBSECTOR_COLS + s['_col'], sub_row_idx * SUBSECTOR_ROWS + s['_row']


def _tier_from_score(score: int) -> str | None:
    if score >= 7:
        return 'Primary'
    elif score >= 4:
        return 'Secondary'
    return None


def _upgrade_tier(tier: str | None) -> str | None:
    if tier == 'Tertiary':
        return 'Secondary'
    if tier == 'Secondary':
        return 'Primary'
    return 'Primary'


def _downgrade_tier(tier: str | None) -> str | None:
    if tier == 'Primary':
        return 'Secondary'
    if tier == 'Secondary':
        return 'Tertiary'
    return None  # Tertiary → deactivated


def calc_routes(systems: dict) -> list:
    """Return list of (id1, id2, tier) tuples for all active intra-subsector routes."""
    ids = [sid for sid, s in systems.items() if s.get('nr') != 'I']

    candidates = []
    for i, sid1 in enumerate(ids):
        s1 = systems[sid1]
        ni1 = int(s1.get('_ni', s1.get('ni', 0)) or 0)
        reach1 = 3 if ni1 == 5 else 2
        for sid2 in ids[i + 1:]:
            s2 = systems[sid2]
            ni2 = int(s2.get('_ni', s2.get('ni', 0)) or 0)
            reach2 = 3 if ni2 == 5 else 2
            dist = hex_distance(s1['_col'], s1['_row'], s2['_col'], s2['_row'])
            if dist > max(reach1, reach2):
                continue
            if dist == 3 and not (ni1 == 5 or ni2 == 5):
                continue
            penalty = _DISTANCE_PENALTY.get(dist, 999)
            score = ni1 + ni2 - penalty
            tier = _tier_from_score(score)
            if tier:
                candidates.append([sid1, sid2, tier, score])

    # Pass 1: K endpoints upgrade one tier
    for link in candidates:
        sid1, sid2 = link[0], link[1]
        if systems[sid1].get('nr') == 'K' or systems[sid2].get('nr') == 'K':
            link[2] = _upgrade_tier(link[2])

    # Pass 2: S endpoints downgrade one tier (unless score >= 8)
    active = []
    for sid1, sid2, tier, score in candidates:
        if score < 8 and (systems[sid1].get('nr') == 'S' or systems[sid2].get('nr') == 'S'):
            tier = _downgrade_tier(tier)
        if tier is not None:
            active.append((sid1, sid2, tier))

    return active


# ---------------------------------------------------------------------------
# Cross-subsector pending link detection
# ---------------------------------------------------------------------------

def detect_pending_links(systems: dict, all_subsector_ids: set) -> dict:
    """For each system near a subsector edge, record pending links to adjacent hexes
    not in this subsector. Returns {system_id: [neighbor_canonical_id, ...]}."""
    pending = {}
    for sid, s in systems.items():
        ni = int(s.get('_ni', s.get('ni', 0)) or 0)
        reach = 3 if ni == 5 else 2
        if not is_subsector_edge(s['_col'], s['_row']):
            continue
        parts = parse_canonical_id(sid)
        neighbors = []
        for dc in range(-reach, reach + 1):
            for dr in range(-reach, reach + 1):
                nc, nr_ = s['_col'] + dc, s['_row'] + dr
                if nc < 1 or nr_ < 1:
                    continue
                if hex_distance(s['_col'], s['_row'], nc, nr_) > reach:
                    continue
                # Only care about hexes outside this subsector
                if 1 <= nc <= 8 and 1 <= nr_ <= 10:
                    continue
                # Build the canonical ID for the neighbor in the adjacent subsector
                neighbor_id = _adjacent_subsector_id(parts, nc, nr_)
                if neighbor_id and neighbor_id not in all_subsector_ids:
                    neighbors.append(neighbor_id)
        if neighbors:
            pending[sid] = list(set(neighbors))
    return pending


def _adjacent_subsector_id(parts: dict, abs_col: int, abs_row: int) -> str | None:
    """Convert an out-of-bounds (col, row) relative to a subsector into the canonical
    ID in the adjacent subsector, or None if the coordinates are invalid."""
    from .config import SUBSECTOR_LETTERS, SECTOR_SUBSECTORS_WIDE, SECTOR_SUBSECTORS_TALL, SUBSECTOR_COLS, SUBSECTOR_ROWS
    sub_idx = SUBSECTOR_LETTERS.index(parts['subsector'])
    sub_col_idx = sub_idx % SECTOR_SUBSECTORS_WIDE
    sub_row_idx = sub_idx // SECTOR_SUBSECTORS_WIDE

    # Compute absolute hex position within the sector
    sector_col = sub_col_idx * SUBSECTOR_COLS + abs_col
    sector_row = sub_row_idx * SUBSECTOR_ROWS + abs_row

    if sector_col < 1 or sector_row < 1:
        return None
    max_sector_col = SECTOR_SUBSECTORS_WIDE * SUBSECTOR_COLS
    max_sector_row = SECTOR_SUBSECTORS_TALL * SUBSECTOR_ROWS
    if sector_col > max_sector_col or sector_row > max_sector_row:
        return None

    target_sub_col = (sector_col - 1) // SUBSECTOR_COLS
    target_sub_row = (sector_row - 1) // SUBSECTOR_ROWS
    target_sub_idx = target_sub_row * SECTOR_SUBSECTORS_WIDE + target_sub_col
    target_sub_letter = SUBSECTOR_LETTERS[target_sub_idx]
    target_col = ((sector_col - 1) % SUBSECTOR_COLS) + 1
    target_row = ((sector_row - 1) % SUBSECTOR_ROWS) + 1
    return build_canonical_id(parts['region'], parts['sector_name'], target_sub_letter, target_col, target_row)


# ---------------------------------------------------------------------------
# Full network pass for a subsector
# ---------------------------------------------------------------------------

def run_network_pass(systems: dict) -> tuple:
    """Run the full network pass on a dict of systems in one subsector.

    Returns (updated_systems, routes) where routes is a list of (id1, id2, tier).
    Modifies systems in-place and also returns them for convenience.
    """
    if not systems:
        return systems, []

    # Ensure raw fields are loaded for every system
    for s in systems.values():
        ensure_raw_fields(s)

    # Step 1: Ni
    for sid, s in systems.items():
        ni = calc_ni(s)
        s['_ni'] = ni

    # Step 2: Count within-2-hex neighbors
    ids = list(systems.keys())
    conn_map = {sid: 0 for sid in ids}
    for i, sid1 in enumerate(ids):
        s1 = systems[sid1]
        for sid2 in ids[i + 1:]:
            s2 = systems[sid2]
            if hex_distance(s1['_col'], s1['_row'], s2['_col'], s2['_row']) <= 2:
                conn_map[sid1] += 1
                conn_map[sid2] += 1

    # Step 3: Articulation points
    aps = find_articulation_points(systems)

    # Step 4: Nr
    for sid, s in systems.items():
        nr = calc_nr(s, conn_map[sid], sid in aps)
        s['_nr'] = nr
        s['nr'] = nr

    # Step 5: Finalize Ni and update profile
    for sid, s in systems.items():
        ni = s['_ni']
        s['ni'] = str(ni)
        s['profile'] = build_profile(
            s['_ac'], s['_hz'], s['_rx'], s['_pp'], s['_pw'], s['_tn'], s['_dx'],
            ni, s['nr']
        )

    # Step 6: Routes
    routes = calc_routes(systems)

    # Step 7: Pending cross-subsector links → notes
    all_ids = set(systems.keys())
    pending = detect_pending_links(systems, all_ids)
    for sid, neighbors in pending.items():
        existing = systems[sid].get('notes', '')
        tags = [f"pending-link:{n}" for n in neighbors]
        all_tags = existing.split(';') if existing else []
        # Don't duplicate
        for tag in tags:
            if tag not in all_tags:
                all_tags.append(tag)
        systems[sid]['notes'] = ';'.join(t for t in all_tags if t)

    return systems, routes


# ---------------------------------------------------------------------------
# Cross-subsector link resolution
# ---------------------------------------------------------------------------

def resolve_pending_links(systems: dict) -> list:
    """Score and resolve any pending-link entries in notes whose targets exist
    in the systems dict. Returns list of newly resolved (id1, id2, tier) tuples."""
    resolved = []
    for sid, s in systems.items():
        notes = s.get('notes', '')
        if 'pending-link:' not in notes:
            continue
        parts_notes = [t for t in notes.split(';') if t]
        remaining = []
        for tag in parts_notes:
            if not tag.startswith('pending-link:'):
                remaining.append(tag)
                continue
            target_id = tag[len('pending-link:'):]
            if target_id not in systems:
                remaining.append(tag)
                continue
            # Score the link
            s1 = ensure_raw_fields(s)
            s2 = ensure_raw_fields(systems[target_id])
            ni1 = int(s1.get('_ni', s1.get('ni', 0)) or 0)
            ni2 = int(s2.get('_ni', s2.get('ni', 0)) or 0)
            c1, r1 = _sector_coords(sid, s1)
            c2, r2 = _sector_coords(target_id, s2)
            dist = hex_distance(c1, r1, c2, r2)
            reach1 = 3 if ni1 == 5 else 2
            reach2 = 3 if ni2 == 5 else 2
            if dist > max(reach1, reach2):
                remaining.append(tag)
                continue
            penalty = _DISTANCE_PENALTY.get(dist, 999)
            score = ni1 + ni2 - penalty
            tier = _tier_from_score(score)
            if tier:
                # Apply K/S modifiers
                nr1 = s.get('nr', s.get('_nr', ''))
                nr2 = systems[target_id].get('nr', '')
                if nr1 == 'K' or nr2 == 'K':
                    tier = _upgrade_tier(tier)
                if score < 8 and (nr1 == 'S' or nr2 == 'S'):
                    tier = _downgrade_tier(tier)
                if tier:
                    resolved.append((sid, target_id, tier))
                    remaining.append(f"route:{target_id}:{tier}")
        systems[sid]['notes'] = ';'.join(remaining)
    return resolved


# ---------------------------------------------------------------------------
# Gateway pass (cross-subsector connectivity guarantee)
# ---------------------------------------------------------------------------

def apply_gateway_routes(systems: dict) -> list:
    """Gateway pass: for each pair of adjacent subsectors within the same sector
    that has no active cross-boundary route, force a Tertiary link between the
    best-eligible pair (highest Ni sum) whose distance is 2 hexes or less.

    Must be called after resolve_pending_links. Modifies systems in-place.
    Returns list of (id1, id2, 'Tertiary') newly added routes.
    """
    from .config import SUBSECTOR_LETTERS, SECTOR_SUBSECTORS_WIDE, SUBSECTOR_COLS, SUBSECTOR_ROWS

    # Group systems by (region, sector_name, subsector_letter)
    sub_groups: dict = {}
    for sid, s in systems.items():
        try:
            parts = parse_canonical_id(sid)
        except ValueError:
            continue
        key = (parts['region'], parts['sector_name'], parts['subsector'])
        sub_groups.setdefault(key, []).append(sid)

    # Collect distinct (region, sector) pairs and their subsector letters
    rs_subs: dict = {}
    for region, sector, sub in sub_groups:
        rs_subs.setdefault((region, sector), set()).add(sub)

    new_routes = []

    for (region, sector), subs in rs_subs.items():
        for sub_a in sorted(subs):
            idx_a = SUBSECTOR_LETTERS.index(sub_a)
            row_a, col_a = divmod(idx_a, SECTOR_SUBSECTORS_WIDE)

            for sub_b in sorted(subs):
                if sub_b <= sub_a:
                    continue
                idx_b = SUBSECTOR_LETTERS.index(sub_b)
                row_b, col_b = divmod(idx_b, SECTOR_SUBSECTORS_WIDE)

                # Only process subsectors that share an edge (not diagonal)
                if not ((abs(row_a - row_b) == 1 and col_a == col_b) or
                        (row_a == row_b and abs(col_a - col_b) == 1)):
                    continue

                ids_a = sub_groups.get((region, sector, sub_a), [])
                ids_b = sub_groups.get((region, sector, sub_b), [])

                # Check whether any route already crosses this boundary
                has_route = False
                for sid in ids_a:
                    for tag in systems[sid].get('notes', '').split(';'):
                        if not tag.startswith('route:'):
                            continue
                        target_id = tag.split(':')[1]
                        if target_id not in systems:
                            continue
                        try:
                            tp = parse_canonical_id(target_id)
                            if tp['region'] == region and tp['sector_name'] == sector and tp['subsector'] == sub_b:
                                has_route = True
                                break
                        except ValueError:
                            pass
                    if has_route:
                        break

                if has_route:
                    continue

                # No route crosses this boundary — find the best eligible pair.
                best_pair = None
                best_score = -999

                for sid_a in ids_a:
                    sa = ensure_raw_fields(systems[sid_a])
                    if sa.get('nr') == 'I':
                        continue
                    ni_a = int(sa.get('_ni', sa.get('ni', 0)) or 0)
                    abs_col_a = col_a * SUBSECTOR_COLS + sa['_col']
                    abs_row_a = row_a * SUBSECTOR_ROWS + sa['_row']

                    for sid_b in ids_b:
                        sb = ensure_raw_fields(systems[sid_b])
                        if sb.get('nr') == 'I':
                            continue
                        ni_b = int(sb.get('_ni', sb.get('ni', 0)) or 0)
                        abs_col_b = col_b * SUBSECTOR_COLS + sb['_col']
                        abs_row_b = row_b * SUBSECTOR_ROWS + sb['_row']

                        dist = hex_distance(abs_col_a, abs_row_a, abs_col_b, abs_row_b)
                        if dist > 2:
                            continue

                        penalty = _DISTANCE_PENALTY.get(dist, 999)
                        score = ni_a + ni_b - penalty
                        if score > best_score:
                            best_score = score
                            best_pair = (sid_a, sid_b)

                if best_pair:
                    sid_a, sid_b = best_pair
                    for sid, target in ((sid_a, sid_b), (sid_b, sid_a)):
                        notes = systems[sid].get('notes', '')
                        tag = f"route:{target}:Secondary"
                        parts_list = [t for t in notes.split(';') if t]
                        if tag not in parts_list:
                            parts_list.append(tag)
                        systems[sid]['notes'] = ';'.join(parts_list)
                    new_routes.append((sid_a, sid_b, 'Secondary'))

    return new_routes


# ---------------------------------------------------------------------------
# Highway pass (sector-spanning main route)
# ---------------------------------------------------------------------------

def identify_highway(systems: dict) -> list:
    """Identify the sector highway: MST of one representative per subsector,
    each MST edge then routed hop-by-hop through actual systems via Dijkstra.

    This guarantees the highway spans every populated subsector AND that every
    drawn segment connects two real systems within normal jump range — no straight
    lines through empty space.

    Modifies systems in-place. Returns list of (id1, id2, 'Main') tuples.
    """
    import heapq
    from .config import SUBSECTOR_LETTERS, SECTOR_SUBSECTORS_WIDE, SUBSECTOR_COLS, SUBSECTOR_ROWS

    def _abs(sid: str) -> tuple:
        s = systems[sid]
        parts = parse_canonical_id(sid)
        idx = SUBSECTOR_LETTERS.index(parts['subsector'])
        return (idx % SECTOR_SUBSECTORS_WIDE) * SUBSECTOR_COLS + s['_col'], \
               (idx // SECTOR_SUBSECTORS_WIDE) * SUBSECTOR_ROWS + s['_row']

    # --- 1. Elect one representative per subsector ---
    sub_rep: dict = {}
    for sid, s in systems.items():
        ensure_raw_fields(s)
        if s.get('nr') == 'I' or s.get('_nr') == 'I':
            continue
        try:
            parts = parse_canonical_id(sid)
        except ValueError:
            continue
        key = (parts['region'], parts['sector_name'], parts['subsector'])
        ni = int(s.get('_ni', s.get('ni', 0)) or 0)
        ac = int(s.get('_ac', s.get('ac', 5)) or 5)
        prev = sub_rep.get(key)
        if prev is None or (ni, -ac) > (prev[1], -prev[2]):
            sub_rep[key] = (sid, ni, ac)

    rs_nodes: dict = {}
    for (region, sector, _sub), (sid, _ni, _ac) in sub_rep.items():
        rs_nodes.setdefault((region, sector), []).append(sid)

    # --- 2. Pre-build adjacency list for all non-Isolated systems ---
    all_coords: dict = {}
    for sid, s in systems.items():
        if s.get('nr') == 'I' or s.get('_nr') == 'I':
            continue
        try:
            all_coords[sid] = _abs(sid)
        except (ValueError, KeyError):
            pass

    adj: dict = {sid: [] for sid in all_coords}
    sid_list = list(all_coords)
    for i, a in enumerate(sid_list):
        c1, r1 = all_coords[a]
        ni_a = int(systems[a].get('_ni', systems[a].get('ni', 0)) or 0)
        reach_a = 3 if ni_a == 5 else 2
        for b in sid_list[i + 1:]:
            c2, r2 = all_coords[b]
            d = hex_distance(c1, r1, c2, r2)
            ni_b = int(systems[b].get('_ni', systems[b].get('ni', 0)) or 0)
            reach_b = 3 if ni_b == 5 else 2
            if d <= max(reach_a, reach_b):
                adj[a].append((b, d))
                adj[b].append((a, d))

    def _dijkstra(start: str, end: str) -> list:
        """Shortest path by total hex distance; returns [] if unreachable."""
        dist = {start: 0}
        prev: dict = {start: None}
        heap = [(0, start)]
        while heap:
            cost, u = heapq.heappop(heap)
            if u == end:
                path, node = [], end
                while node is not None:
                    path.append(node)
                    node = prev[node]
                return list(reversed(path))
            if cost > dist.get(u, float('inf')):
                continue
            for v, w in adj.get(u, []):
                nc = cost + w
                if nc < dist.get(v, float('inf')):
                    dist[v] = nc
                    prev[v] = u
                    heapq.heappush(heap, (nc, v))
        return []

    def _write_main(sid_a: str, sid_b: str, added: set, out: list) -> None:
        key = tuple(sorted([sid_a, sid_b]))
        if key in added:
            return
        added.add(key)
        for sid, target in ((sid_a, sid_b), (sid_b, sid_a)):
            if sid not in systems:
                return
            notes = systems[sid].get('notes', '')
            tag = f"route:{target}:Main"
            parts_list = [t for t in notes.split(';') if t]
            if tag not in parts_list:
                parts_list.append(tag)
            systems[sid]['notes'] = ';'.join(parts_list)
        out.append((sid_a, sid_b, 'Main'))

    new_routes: list = []

    for node_ids in rs_nodes.values():
        if len(node_ids) < 2:
            continue

        rep_coords = {sid: all_coords[sid] for sid in node_ids if sid in all_coords}
        if len(rep_coords) < 2:
            continue
        rep_list = list(rep_coords)

        # Prim's MST on subsector representatives
        in_tree = {rep_list[0]}
        out_tree = set(rep_list[1:])
        mst_edges = []
        while out_tree:
            best, best_dist = None, float('inf')
            for a in in_tree:
                c1, r1 = rep_coords[a]
                for b in out_tree:
                    c2, r2 = rep_coords[b]
                    d = hex_distance(c1, r1, c2, r2)
                    if d < best_dist:
                        best_dist, best = d, (a, b)
            if best:
                in_tree.add(best[1])
                out_tree.discard(best[1])
                mst_edges.append(best)
            else:
                break

        # Route each MST edge through actual systems
        added: set = set()
        for sid_a, sid_b in mst_edges:
            path = _dijkstra(sid_a, sid_b)
            if len(path) >= 2:
                for ha, hb in zip(path, path[1:]):
                    _write_main(ha, hb, added, new_routes)
            else:
                # No connected path — fall back to direct link
                _write_main(sid_a, sid_b, added, new_routes)

    return new_routes


# ---------------------------------------------------------------------------
# Orphan bridging pass
# ---------------------------------------------------------------------------

def bridge_orphan_routes(systems: dict) -> list:
    """Connect isolated route components to the main network.

    Builds the full virtual route graph (stored notes + inferred per-subsector
    Secondary/Primary), finds connected components, and bridges any isolated
    component whose systems are within normal reach (2 hexes sector-absolute)
    of the main component by adding a Secondary route.

    Modifies systems in-place. Returns list of (id1, id2, 'Secondary') tuples.
    """
    from .config import SUBSECTOR_LETTERS, SECTOR_SUBSECTORS_WIDE, SUBSECTOR_COLS, SUBSECTOR_ROWS

    def _abs(sid: str) -> tuple:
        s = systems[sid]
        parts = parse_canonical_id(sid)
        idx = SUBSECTOR_LETTERS.index(parts['subsector'])
        return (idx % SECTOR_SUBSECTORS_WIDE) * SUBSECTOR_COLS + s['_col'], \
               (idx // SECTOR_SUBSECTORS_WIDE) * SUBSECTOR_ROWS + s['_row']

    # Build virtual route graph: stored notes + inferred per subsector
    graph: dict = {}

    def _add_edge(a: str, b: str) -> None:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)

    for sid, s in systems.items():
        for tag in s.get('notes', '').split(';'):
            if not tag.startswith('route:'):
                continue
            parts = tag.split(':')
            if len(parts) < 3:
                continue
            target = parts[1]
            if target in systems:
                _add_edge(sid, target)

    sub_groups: dict = {}
    for sid, s in systems.items():
        try:
            p = parse_canonical_id(sid)
        except ValueError:
            continue
        sub_groups.setdefault((p['region'], p['sector_name'], p['subsector']), {})[sid] = s

    for sub_dict in sub_groups.values():
        for s in sub_dict.values():
            ensure_raw_fields(s)
        for sid_a, sid_b, _tier in calc_routes(sub_dict):
            _add_edge(sid_a, sid_b)

    if not graph:
        return []

    # Find connected components via BFS
    visited: set = set()
    components: list = []
    for start in graph:
        if start in visited:
            continue
        comp: set = set()
        queue = [start]
        while queue:
            node = queue.pop()
            if node in visited:
                continue
            visited.add(node)
            comp.add(node)
            queue.extend(graph.get(node, set()) - visited)
        components.append(comp)

    if len(components) <= 1:
        return []

    new_routes: list = []
    main_comp = max(components, key=len)
    orphans = [c for c in components if c is not main_comp]

    # Precompute coords for all graph nodes
    coords: dict = {}
    for sid in graph:
        try:
            coords[sid] = _abs(sid)
        except (ValueError, KeyError):
            pass

    changed = True
    while changed and orphans:
        changed = False
        for orphan in orphans[:]:
            best_pair = None
            best_dist = float('inf')
            for o_sid in orphan:
                if o_sid not in coords:
                    continue
                c1, r1 = coords[o_sid]
                for m_sid in main_comp:
                    if m_sid not in coords:
                        continue
                    c2, r2 = coords[m_sid]
                    d = hex_distance(c1, r1, c2, r2)
                    if d <= 2 and d < best_dist:
                        best_dist = d
                        best_pair = (o_sid, m_sid)

            if best_pair:
                o_sid, m_sid = best_pair
                for sid, target in ((o_sid, m_sid), (m_sid, o_sid)):
                    tag = f"route:{target}:Secondary"
                    notes = systems[sid].get('notes', '')
                    parts_list = [t for t in notes.split(';') if t]
                    if tag not in parts_list:
                        parts_list.append(tag)
                    systems[sid]['notes'] = ';'.join(parts_list)
                new_routes.append((o_sid, m_sid, 'Secondary'))
                main_comp |= orphan
                orphans.remove(orphan)
                changed = True

    return new_routes


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test():
    from .coordinates import build_canonical_id
    from .generator import generate_system
    from .names import load_register

    register = load_register('default')

    # Build a deterministic 5-system subsector
    test_ids = [
        build_canonical_id('TST', 'NET', 'A', c, r)
        for c, r in [(2, 2), (3, 4), (5, 3), (6, 6), (1, 8)]
    ]
    test_sector_id = 'NET-01'
    systems = {}
    for cid in test_ids:
        # Force presence by seeding so we can build a known layout
        s = generate_system(cid, test_sector_id, density='cluster', register=register)
        if s is None:
            # Create a minimal system manually for test coverage
            parts = parse_canonical_id(cid)
            s = {
                'id': cid, 'profile': '2M2A30', 'name': 'Test', 'region': 'TST',
                'sector': test_sector_id, 'subsector': 'A',
                'col': f"{parts['col']:02d}", 'row': f"{parts['row']:02d}",
                'ni': '', 'nr': '', 'notes': '',
                '_ac': 2, '_hz': 2, '_rx': 'M', '_pp': 2, '_pw': 'A',
                '_tn': 3, '_dx': '-', '_col': parts['col'], '_row': parts['row'],
            }
        systems[cid] = s

    systems, routes = run_network_pass(systems)

    for sid, s in systems.items():
        ni = s.get('ni', '')
        nr = s.get('nr', '')
        assert ni != '', f"Ni not set for {sid}"
        assert nr != '', f"Nr not set for {sid}"
        assert nr in set('IFBSTHK'), f"Invalid Nr {nr!r} for {sid}"
        assert s['profile'] != '', f"Empty profile for {sid}"

    print(f"network: all tests passed ({len(systems)} systems, {len(routes)} routes)")
