"""Race Against Machine bot.

At init:  a minimum-curvature racing line inside the track edges, and a speed profile along it
          (corner limit -> braking envelope), from the car's own constants and a grip estimate.
Each tick: find where we are on the line, steer with curvature feed-forward + error feedback,
          set throttle/brake to follow the speed profile without asking more than the tyres give,
          trigger boost on straights, and measure the hidden grip whenever the steering is clipped.

Only stdlib. Every number about the car comes from init["constants"].
"""

import json
import math
import os
import sys

# ---- tuning (RAM_<NAME> environment variables override them, for offline sweeps only) ----
def _tune(name, value):
    return float(os.environ.get("RAM_" + name, value))


EDGE = _tune("EDGE", 1.0)            # metres kept from the track edge by the racing line
MARGIN = _tune("MARGIN", 0.98)       # share of the estimated grip the speed profile uses
BRAKE_EFF = _tune("BRAKE_EFF", 0.90)  # share of the available braking the profile counts on
CTRL_GRIP = _tune("CTRL_GRIP", 0.99)  # share of the estimated grip the controller may ask for
LOOK_BRAKE = _tune("LOOK_BRAKE", 0.9)  # brake early when a point ahead needs this share of our braking
MU_DEFAULT = [0.95, 0.55, 0.35]   # asphalt, gravel, grass: the lowest possible values
ROLL = [0.01, 0.05, 0.6, 0.03]
PROBE_EVERY = 100     # ticks between grip probes on straights
SAFE = 3.7            # centre-to-centre lateral distance to drive beside another car (radii 1.5 + 1.5)
TRAFFIC_STEP = _tune("TRAFFIC_STEP", 0.12)   # most our lateral offset moves per tick (m)
FOLLOW_GAP = _tune("FOLLOW_GAP", 6.0)        # metres behind a car we cannot pass (+ 0.08 s x its speed)
DEBUG = bool(os.environ.get("RAM_DEBUG"))
DEBUG_CAR = os.environ.get("RAM_DEBUG_CAR")     # only this car id logs (multi-car tests)
SMOOTH_K = _tune("SMOOTH_K", 0)
SMOOTH_H = _tune("SMOOTH_H", 1)
PROBE_CORNER = _tune("PROBE_CORNER", 0)

log = lambda *a: print(*a, file=sys.stderr)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def racing_line(points, edge):
    """Offsets along the normal that minimise curvature (biharmonic Gauss-Seidel, coarse to fine)."""
    n = len(points)
    cx = [p[0] for p in points]
    cy = [p[1] for p in points]
    nx, ny, half = [], [], []
    for i in range(n):
        a, b = points[i - 1], points[(i + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        l = math.hypot(dx, dy)
        nx.append(-dy / l)
        ny.append(dx / l)
        half.append(max(0.0, points[i][2] / 2 - edge))
    off = [0.0] * n
    for stride, iters in ((16, 300), (8, 200), (4, 120), (2, 80), (1, 50)):
        idx = list(range(0, n, stride))
        m = len(idx)
        px = [cx[i] + off[i] * nx[i] for i in idx]
        py = [cy[i] + off[i] * ny[i] for i in idx]
        lcx = [cx[i] for i in idx]
        lcy = [cy[i] for i in idx]
        lnx = [nx[i] for i in idx]
        lny = [ny[i] for i in idx]
        lh = [half[i] for i in idx]
        lo = [off[i] for i in idx]
        for _ in range(iters):
            for k in range(m):
                a2, a1, b1, b2 = k - 2, k - 1, (k + 1) % m, (k + 2) % m
                tx = (-px[a2] + 4 * px[a1] + 4 * px[b1] - px[b2]) / 6
                ty = (-py[a2] + 4 * py[a1] + 4 * py[b1] - py[b2]) / 6
                o = (tx - lcx[k]) * lnx[k] + (ty - lcy[k]) * lny[k]
                h = lh[k]
                o = -h if o < -h else h if o > h else o
                lo[k] = o
                px[k] = lcx[k] + o * lnx[k]
                py[k] = lcy[k] + o * lny[k]
        for k, i in enumerate(idx):
            off[i] = lo[k]
        if stride > 1:
            for k in range(m):
                i = idx[k]
                j = idx[k + 1] if k + 1 < m else n
                for s in range(i + 1, j):
                    u = (s - i) / (j - i)
                    o = off[i] * (1 - u) + off[j % n] * u
                    off[s] = max(-half[s], min(half[s], o))
    return [(cx[i] + off[i] * nx[i], cy[i] + off[i] * ny[i]) for i in range(n)], off


class Bot:
    def __init__(self, init):
        self.me = init["you"]
        self.debug = DEBUG and (DEBUG_CAR is None or DEBUG_CAR == str(self.me))
        k = self.k = init["constants"]
        self.dt = k["DT"]
        pts = init["track"]["points"]
        self.n = n = len(pts)
        self.surf = [p[3] for p in pts]
        line, self.lo = racing_line(pts, EDGE)    # lo: line offset from the centerline (left +)
        self.line = line
        self.half = [p[2] / 2 for p in pts]
        self.lx = [p[0] for p in line]
        self.ly = [p[1] for p in line]
        # segment lengths, cumulative distance, headings
        self.ds = [math.hypot(self.lx[(i + 1) % n] - self.lx[i], self.ly[(i + 1) % n] - self.ly[i]) for i in range(n)]
        self.S = [0.0] * n
        for i in range(1, n):
            self.S[i] = self.S[i - 1] + self.ds[i - 1]
        self.L = self.S[-1] + self.ds[-1]
        self.hd = [math.atan2(self.ly[(i + 1) % n] - self.ly[i], self.lx[(i + 1) % n] - self.lx[i]) for i in range(n)]
        # signed curvature from the circle through i-2, i, i+2 (positive = left)
        self.kap = []
        for i in range(n):
            ax, ay = line[i - 2]
            bx, by = line[i]
            cx, cy = line[(i + 2) % n]
            ab = math.hypot(bx - ax, by - ay)
            bc = math.hypot(cx - bx, cy - by)
            ca = math.hypot(ax - cx, ay - cy)
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            self.kap.append(0.0 if ab * bc * ca < 1e-9 else 2 * cross / (ab * bc * ca))
        # smooth versions for the controller: heading at each point (central difference) and
        # curvature averaged over neighbours, both interpolated between points
        self.ph = [math.atan2(self.ly[(i + 1) % n] - self.ly[i - 1], self.lx[(i + 1) % n] - self.lx[i - 1]) for i in range(n)]
        self.ks = [(self.kap[i - 2] + 2 * self.kap[i - 1] + 3 * self.kap[i] + 2 * self.kap[(i + 1) % n] + self.kap[(i + 2) % n]) / 9
                   for i in range(n)]
        self.mu = list(MU_DEFAULT)
        self.mu_measured = [False, False, False]
        self.idx = None
        self.prev = None          # (state, steer) of the last tick, for grip measurement
        self.last_probe = -PROBE_EVERY
        self.profile_mu = None
        self.profile_tick = -10**9
        self.v2 = None
        self.compute_profile(0.0, 0.0)
        # traffic: our lateral offset from the racing line (left +), where we want it, other cars' line index
        self.off = None
        self.off_target = 0.0
        self.oidx = {}
        self.pass_id = None
        self.pass_side = 0
        self.dbg_threat = None
        self.dbg_reason = ''

    # ---------- model ----------
    def tyre_grip(self, d):
        k = self.k
        used = min(d, k["TYRE_LIFE"]) / k["TYRE_LIFE"]
        g = k["TYRE_GRIP"] * (1 - k["TYRE_WEAR"] * used)
        if d > k["TYRE_LIFE"]:
            g *= 1 - k["TYRE_CLIFF"] * min(1.0, (d - k["TYRE_LIFE"]) / k["TYRE_CLIFF_LENGTH"])
        return g

    def compute_profile(self, dist_now, s_now):
        """Max speed^2 at every line point, for tyre wear from here on and the current grip estimate."""
        k, n, G = self.k, self.n, self.k["G"]
        DF, DRAG, BRAKE = k["DOWNFORCE"], k["DRAG"], k["BRAKE_ACCEL"]
        vtop2 = (k["REV_LIMIT_SPEED"] + 5) ** 2
        L, S, kap, ds, surf = self.L, self.S, self.kap, self.ds, self.surf
        mu_i = [0.0] * n
        v2 = [0.0] * n
        for i in range(n):
            tg = self.tyre_grip(dist_now + (S[i] - s_now) % L)
            mu = MARGIN * self.mu[surf[i]] * tg
            mu_i[i] = mu
            c = abs(kap[i])
            if c < 1e-6:
                v2[i] = vtop2
                continue
            a = mu * G / c
            den = 1 - a * DF
            x = a / den if den > 1e-9 else vtop2
            if DF < 0 and 1 + DF * x < 0.5:
                x = 0.5 * a
            v2[i] = min(x, vtop2)
        for _ in range(2):
            for i in range(n - 1, -1, -1):
                j = i + 1 if i + 1 < n else 0
                v2n = v2[j]
                muG = mu_i[i] * G * max(0.5, 1 + DF * v2n)
                lat = v2n * abs(kap[i])
                avail = math.sqrt(max(0.0, muG * muG - lat * lat))
                dec = min(BRAKE, avail) * BRAKE_EFF + DRAG * v2n + ROLL[surf[i]] * math.sqrt(v2n)
                lim = v2n + 2 * dec * ds[i]
                if lim < v2[i]:
                    v2[i] = lim
        self.v2 = v2
        self.mu_i = mu_i
        self.profile_mu = tuple(self.mu)

    def prof_v(self, s):
        """Profile speed at line distance s (interpolated)."""
        s %= self.L
        i = self.locate(s)
        j = (i + 1) % self.n
        u = (s - self.S[i]) / self.ds[i] if self.ds[i] > 0 else 0
        return math.sqrt(max(0.0, self.v2[i] * (1 - u) + self.v2[j] * u))

    def locate(self, s):
        """Index of the line segment containing distance s (binary search)."""
        lo, hi = 0, self.n - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.S[mid] <= s:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def project(self, x, y):
        """Closest point on the line for our car: (segment index, s, lateral offset positive left)."""
        i, s, e = self.project_pt(x, y, self.idx)
        self.idx = i
        return i, s, e

    def project_pt(self, x, y, hint):
        """Closest point on the line, searching near `hint` (a segment index) if given."""
        n = self.n
        rng = range(n) if hint is None else range(hint - 4, hint + 12)
        best = None
        for ii in rng:
            i = ii % n
            j = (i + 1) % n
            ax, ay = self.lx[i], self.ly[i]
            dx, dy = self.lx[j] - ax, self.ly[j] - ay
            l2 = dx * dx + dy * dy
            t = ((x - ax) * dx + (y - ay) * dy) / l2 if l2 > 0 else 0
            t = 0.0 if t < 0 else 1.0 if t > 1 else t
            px, py = ax + t * dx, ay + t * dy
            d2 = (x - px) ** 2 + (y - py) ** 2
            if best is None or d2 < best[0]:
                side = dx * (y - ay) - dy * (x - ax)
                best = (d2, i, t, math.copysign(math.sqrt(d2), side))
        _, i, t, e = best
        if hint is not None and best[0] > 400:   # lost (e.g. after a spin): full search
            return self.project_pt(x, y, None)
        return i, self.S[i] + t * self.ds[i], e

    # ---------- traffic ----------
    def target_v(self, sa, off, frac=1.0):
        """Profile speed at line distance sa, for a path `off` metres beside the line, using only
        `frac` of the grip (less while we move sideways: that needs grip too)."""
        v = self.prof_v(sa)
        if abs(off) > 0.3 or frac < 1.0:
            j = self.locate(sa % self.L)
            kp = self.kap[j]
            ko = abs(kp) / max(0.3, 1 - kp * off)
            if ko > 1e-6:
                a = frac * self.mu_i[j] * self.k["G"] / ko
                den = 1 - a * self.k["DOWNFORCE"]
                if den > 1e-9:
                    vo = math.sqrt(a / den)
                    if vo < v:
                        v = vo
        return v

    def clamp_edges(self, c, i0, dist):
        """Offset c moved inside the track (EDGE m from both edges, like the racing line) over the next `dist` metres."""
        n = self.n
        for q in range(int(dist / 5) + 2):
            p = (i0 + q) % n
            left = self.half[p] - self.lo[p] - EDGE
            right = -(self.half[p] + self.lo[p]) + EDGE
            if c > left:
                c = left
            if c < right:
                c = right
        return c

    def lane_free(self, c, others, ignore=None, v=0.0):
        """No car in the way of moving from our offset to c: one alongside us between the two, or one
        up to 25 m ahead in that band that we would catch. Cars behind us do not block."""
        lo_, hi_ = min(self.off, c) - SAFE + 0.2, max(self.off, c) + SAFE - 0.2
        for gap, oe, vo, cid in others:
            if cid == ignore or not (lo_ < oe < hi_):
                continue
            if -5.5 < gap <= 3.0:
                return False
            if 3.0 < gap < 25 and vo < v + 3.0:
                return False
        return True

    def plan_traffic(self, others, i, s, v):
        """Picks our lateral offset (pass a slower car if there is room) and returns (gap, speed) of
        a car we must follow, or None."""
        look = max(30.0, 2.5 * v + 10)
        threat = None
        for o in others:
            gap, oe, vo, cid = o
            if 0 < gap < look and abs(oe - self.off) < SAFE and (v - vo > -0.5 or gap < 10):
                if threat is None or gap < threat[0]:
                    threat = o
        follow = None
        target = self.off_target
        self.dbg_threat = threat
        if threat is not None:
            gap, oe, vo, cid = threat
            best = None
            # pass a car that is slower than us now, or slower than we could go in the next corners
            potential = min(self.target_v(s + d, 0.0) for d in (gap, gap + 30, gap + 60))
            self.dbg_reason = "nopot%.1f" % potential
            if v - vo > 0.3 or potential > vo + 1.0:
                self.dbg_reason = "blocked"
                for c in (oe + SAFE + 0.4, oe - SAFE - 0.4):
                    c = self.clamp_edges(c, i, gap + 30)
                    if abs(c - oe) < SAFE - 0.3:
                        self.dbg_reason += "E"
                    elif not self.lane_free(c, others, cid, v):
                        self.dbg_reason += "L"
                    else:
                        cost = abs(c - self.off)
                        if cid == self.pass_id and (c > oe) == (self.pass_side > 0):
                            cost -= 10.0     # keep the side we already chose
                        if best is None or cost < best:
                            best, target = cost, c
                            self.dbg_reason = "pass" 
            if best is None:
                follow = (gap, vo)
            else:
                self.pass_id, self.pass_side = cid, (1 if target > oe else -1)
        elif abs(self.off_target) > 0.01 and self.lane_free(0.0, others, None, v):
            target = 0.0       # clear: back to the racing line
            self.pass_id = None
        # far enough ahead that we can still move there in time (TRAFFIC_STEP per tick)
        self.off_target = self.clamp_edges(target, i, max(20.0, 2.5 * v))
        step = TRAFFIC_STEP
        self.off += max(-step, min(step, self.off_target - self.off))
        return follow

    # ---------- grip measurement ----------
    def measure(self, car):
        """If last tick's steering was clipped by grip, the heading change gives the surface mu exactly."""
        if self.prev is None:
            return
        p, steer = self.prev
        k = self.k
        if car["damage"] != p["damage"] or p["surface"] == 2 or abs(steer) < 0.05:
            return
        h0 = p["heading"]
        vlong = p["vx"] * math.cos(h0) + p["vy"] * math.sin(h0)
        if abs(vlong) < k["YAW_FULL_SPEED"]:
            return
        yaw = abs(wrap(car["heading"] - h0)) / self.dt
        requested = abs(steer) * k["YAW_MAX"] * min(1.0, abs(vlong) / k["YAW_FULL_SPEED"])
        if yaw <= 1e-6 or yaw >= requested * (1 - 1e-5):
            return
        mu_eff = yaw * max(abs(vlong), 1.0) / (k["YAW_GRIP"] * k["G"])
        mu = mu_eff / (self.tyre_grip(p["distance"]) * max(0.5, 1 + k["DOWNFORCE"] * vlong * vlong))
        s = p["surface"]
        if s == 3:
            mu, s = mu / k["KERB_GRIP"], 0
        if not self.mu_measured[s] or abs(mu - self.mu[s]) > 1e-4:
            log(f"grip surface {s}: {mu:.4f} (was {self.mu[s]:.4f})")
        self.mu[s] = mu
        self.mu_measured[s] = True
        if s == 0 and not self.mu_measured[1]:
            # gravel is unknown until we measure it: keep the safe minimum
            pass

    # ---------- control ----------
    def tick(self, msg):
        k = self.k
        car = next(c for c in msg["cars"] if c["id"] == self.me)
        t = msg["tick"]
        self.measure(car)
        x, y, h = car["x"], car["y"], car["heading"]
        vx, vy = car["vx"], car["vy"]
        v = math.hypot(vx, vy)
        vlong = vx * math.cos(h) + vy * math.sin(h)
        i, s, e = self.project(x, y)
        if self.off is None:
            self.off = self.off_target = e     # start where we stand on the grid
        # other cars on the track, relative to us along the line
        others = []
        for c in msg["cars"]:
            cid = c["id"]
            if cid == self.me or c["finished"] or c["dnf"]:
                continue
            oi, os_, oe = self.project_pt(c["x"], c["y"], self.oidx.get(cid))
            self.oidx[cid] = oi
            gap = (os_ - s) % self.L
            if gap > self.L / 2:
                gap -= self.L
            vo = c["vx"] * math.cos(self.ph[oi]) + c["vy"] * math.sin(self.ph[oi])
            others.append((gap, oe, vo, cid))
        off_before = self.off
        follow = self.plan_traffic(others, i, s, v)
        e_rel = e - self.off
        off_rate = (self.off - off_before) / self.dt

        # re-plan when the grip estimate changed, and now and then for tyre wear
        if tuple(self.mu) != self.profile_mu or t - self.profile_tick > 200:
            self.compute_profile(car["distance"], s)
            self.profile_tick = t

        G, dt = k["G"], self.dt
        surf_now = car["surface"]
        # grip here, from our estimate, with a small reserve
        smu = self.mu[0] * k["KERB_GRIP"] if surf_now == 3 else self.mu[min(surf_now, 2)]
        # the controller may use (almost) all of the measured grip: the speed profile keeps the
        # margin, so there is grip left over for steering corrections
        muG = CTRL_GRIP * smu * self.tyre_grip(car["distance"]) * G * max(0.5, 1 + k["DOWNFORCE"] * vlong * vlong)
        off2 = self.off_target
        frac = 0.9 if abs(off2 - self.off) > 0.2 else 1.0     # still moving sideways
        v_next = min(self.target_v(s + v * dt, self.off, frac), self.target_v(s + v * dt, off2, frac))
        a_req = (v_next - v) / dt

        # ---- steering: curvature feed-forward + heading/lateral feedback ----
        look = (s + max(v, 5) * dt) % self.L
        j = self.locate(look)
        j2 = (j + 1) % self.n
        u = (look - self.S[j]) / self.ds[j] if self.ds[j] > 0 else 0.0
        if SMOOTH_K:
            kap_ff = self.ks[j] * (1 - u) + self.ks[j2] * u
        else:
            kap_ff = self.kap[j] * (1 - u) + self.kap[j2] * u
        if SMOOTH_H:
            line_h = self.ph[j] + wrap(self.ph[j2] - self.ph[j]) * u
        else:
            line_h = self.hd[j]
        if abs(self.off) > 0.01:     # curvature of the path offset from the line
            kap_ff = kap_ff / max(0.3, 1 - kap_ff * self.off)
        target_h = line_h + math.atan2(off_rate - 1.2 * e_rel, max(v, 6.0))
        yaw_des = vlong * kap_ff + wrap(target_h - h) / (2.5 * dt)
        # friction circle: never ask the tyres for more sideways grip than they have
        # (past it they slide and keep only SLIDE_FACTOR); when too fast, keep some for braking
        lat_share = 0.98 if v - v_next < 1.0 else 0.75
        turn_scale = min(1.0, abs(vlong) / k["YAW_FULL_SPEED"])
        # Exact sideways demand: after turning by dh this tick, the engine tries to remove all of
        # the velocity across the new heading in one tick: aSide = v * sin(slip - dh) / dt.
        # Choose dh so that this stays inside the grip (and so any slide left over is removed).
        slip = wrap(math.atan2(vy, vx) - h) if v > 0.5 else 0.0
        sgn = 1.0 if vlong >= 0 else -1.0
        grip_yaw = k["YAW_GRIP"] * muG / CTRL_GRIP / max(abs(vlong), 1.0)   # the engine's own yaw limit
        yaw_max = min(k["YAW_MAX"] * turn_scale, grip_yaw * 0.999)
        dh = max(-yaw_max, min(yaw_max, yaw_des)) * sgn * dt
        if vlong > 4:
            w = math.asin(min(1.0, lat_share * muG * dt / v))
            dh = max(slip - w, min(slip + w, dh))
            dh = max(-yaw_max * dt, min(yaw_max * dt, dh))
        yaw_des = dh / dt * sgn
        steer = yaw_des / (k["YAW_MAX"] * max(turn_scale, 0.05))
        if vlong < 0:
            steer = -steer
        steer = max(-1.0, min(1.0, steer))

        # grip probe: one full-lock tick. The clipped turn gives the surface grip exactly.
        # A surface we have not measured yet is probed as soon as we are on it (corner or not,
        # turning the way we already turn); a measured one is re-checked now and then on straights.
        probe = False
        near = any(abs(o[0]) < 40 for o in others)
        if surf_now in (0, 1) and v > 12 and abs(e_rel) < 3 and t > 20 and v - v_next < 3 and not near:
            first = (not self.mu_measured[surf_now] and t - self.last_probe > 4
                     and (PROBE_CORNER or abs(self.kap[i]) < 0.003) and abs(vlong * yaw_des) < 0.5 * muG)
            again = t - self.last_probe > PROBE_EVERY and abs(self.kap[i]) < 0.003 and abs(e_rel) < 2
            if first or again:
                if abs(yaw_des) > 0.02:
                    steer = 1.0 if (yaw_des > 0) == (vlong > 0) else -1.0
                else:
                    steer = 1.0 if e_rel < 0 else -1.0
                probe = True
                self.last_probe = t

        # ---- speed: follow the profile ----
        power = 1 - k["DAMAGE_POWER_LOSS"] * car["damage"]
        vv = max(abs(vlong), 1.0)
        revs = 1.0 if vlong < k["REV_LIMIT_SPEED"] else 0.0
        engine = min(k["ENGINE_ACCEL"], k["ENGINE_POWER"] / vv) * revs * power
        # sideways demand of the turn we will actually get (a probe turns at the grip limit)
        if probe:
            dh = math.copysign(yaw_max, steer * sgn) * sgn * dt
        lat = abs(v * math.sin(slip - dh)) / dt
        avail = math.sqrt(max(0.0, muG * muG - lat * lat))
        drag = k["DRAG"] * v * v + ROLL[min(surf_now, 3)] * v

        # boost
        boost = 0
        extra = 0.0
        if a_req > 0 and v > 30:
            ahead_min = min(self.prof_v(s + d) for d in (20, 50, 90, 140))
            if k["BOOST_SYSTEM"] == 1:
                pushing = car.get("boostActive", False)
                if pushing or (car["energy"] >= 0.999 and ahead_min > v + 8):
                    boost = 1
                    extra = min(k["ENGINE_ACCEL"], k["ENGINE_POWER"] / vv) * k["OVERBOOST_SHARE"] * revs * power
            elif car["energy"] > 0.01 and v > 42 and ahead_min > v + 5:
                boost = 1
                extra = min(k["BOOST_ACCEL"], k["BOOST_POWER"] / vv) * revs * power

        # look ahead: the deceleration needed to be at the profile speed at points ahead.
        # If it gets close to what the tyres can give right now, start braking already
        # (the profile assumed full braking; steering corrections and gravel can take some of it).
        brake_cap = min(k["BRAKE_ACCEL"], avail)
        need_ahead = 0.0
        if v > 5:
            for d in (2 * v * dt, 4 * v * dt, 8 * v * dt, 15.0, 30.0, 50.0):
                vp = min(self.target_v(s + d, self.off, frac), self.target_v(s + d, off2, frac))
                if v > vp:
                    need_ahead = max(need_ahead, (v * v - vp * vp) / (2 * d) - drag)
        # a car ahead in our lane that we cannot pass: stop closing in before we reach it,
        # and do not drive faster than it once we are close
        if follow is not None:
            fgap, fv = follow
            closing = v - fv
            # far away and already at corner speed: it will speed up again, our own profile is enough
            near = fgap < 25 or fv < 0.93 * self.target_v(s + fgap, self.off)
            if closing > 0 and near:
                need_ahead = max(need_ahead, closing * closing / (2 * max(fgap - 5.0, 0.5)) / LOOK_BRAKE)
            v_cap = fv + 0.5 * (fgap - FOLLOW_GAP - 0.08 * fv)
            a_req = min(a_req, (v_cap - v) / dt)
        if a_req >= 0 and need_ahead < LOOK_BRAKE * brake_cap:
            want = min(a_req + drag, avail)
            if engine + extra > 1e-6:
                throttle = (want - extra) / engine if engine > 1e-6 else 1.0
                throttle = max(0.02 if boost else 0.0, min(1.0, throttle))
            else:
                throttle = 1.0
        else:
            need = max(-a_req - drag, need_ahead if need_ahead >= LOOK_BRAKE * brake_cap else 0.0)
            if need <= 0:
                throttle = max(0.0, min(1.0, (a_req + drag) / engine)) if engine > 1e-6 else 0.0
            else:
                throttle = -max(0.0, min(1.0, min(need, brake_cap) / k["BRAKE_ACCEL"]))
            boost = 0

        # stuck / facing the wrong way: reverse out
        if v < 1.0 and abs(wrap(self.hd[i] - h)) > 2.0 and t > 40:
            throttle, steer = -1.0, -steer

        if self.debug:
            log(f"D {t} {s:.1f} {v:.2f} {v_next:.2f} {throttle:.3f} {steer:.3f} {e:.2f} {surf_now} {boost} {car['damage']:.3f} {self.off:.2f} {follow is not None} {self.off_target:.2f} {self.dbg_threat and tuple(round(q, 1) for q in self.dbg_threat)} {self.dbg_reason}")
        steer = float(f"{steer:.6f}")      # exactly what the engine will receive
        throttle = float(f"{throttle:.6f}")
        self.prev = (car, steer)
        if t % 4 == 0:
            tx = self.lx[(j + 2) % self.n]
            ty = self.ly[(j + 2) % self.n]
            log(f"@ dot {tx:.1f} {ty:.1f}; say {v * 3.6:.0f}/{v_next * 3.6:.0f} mu {self.mu[0]:.3f}")
        return throttle, steer, boost


def main():
    import gc
    bot = None
    for line in sys.stdin:
        msg = json.loads(line)
        typ = msg.get("type")
        if typ == "init":
            bot = Bot(msg)
            gc.collect()
            gc.disable()   # no collector pauses during the race (nothing here makes cycles)
            continue
        if typ != "tick" or bot is None:
            continue
        try:
            th, st, bo = bot.tick(msg)
        except Exception as ex:  # never die: a dead bot is a DNF
            log(f"error: {ex!r}")
            th, st, bo = 0.3, 0.0, 0
        print(f"{th} {st} {bo}", flush=True)


main()
