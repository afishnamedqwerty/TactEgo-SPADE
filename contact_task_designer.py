"""Offline example of inverse task design for a fixed ideal two-pad interface.

Python 3.10+, standard library.  python contact_task_designer.py --test
python contact_task_designer.py --target 0.90 --seed 7
Outputs JSON proposals for subsequent scene compilation. This is NOT a robot
controller, physics backend, sensor calibration, or evidence of real feasibility.
All calibration and design values below are hypothetical. No device access.
"""
from dataclasses import dataclass, asdict, replace
from hashlib import sha256
import json, math, random, argparse, unittest


@dataclass(frozen=True)
class Interface:
    half_span_m: float = .03
    patch_area_m2: float = .00012
    pressure_limit_pa: float = 14000.
    per_pad_force_limit_n: float = 2.
    gravity_m_s2: float = 9.81

    def capacity(self):
        if not all(math.isfinite(x) and x > 0 for x in asdict(self).values()):
            raise ValueError("positive finite interface values required")
        return min(self.pressure_limit_pa * self.patch_area_m2,
                   self.per_pad_force_limit_n)


@dataclass(frozen=True)
class Scene:
    mass_kg: float
    friction: float
    com_x_m: float
    external_torque_y_nm: float = 0.


def demand(hand, scene):
    """Static equilibrium at pad midpoint O. Pads at x = -r,+r.
    Forces on object. No patch couples, normal imbalance or other support.
    The external torque is an independently applied, world-aligned couple.
    """
    limit = hand.capacity()
    if (not all(math.isfinite(x) for x in asdict(scene).values())
        or scene.mass_kg <= 0 or scene.friction <= 0
        or abs(scene.com_x_m) >= hand.half_span_m):
        raise ValueError("outside idealized problem definition")
    weight = hand.gravity_m_s2 * scene.mass_kg
    moment = weight * scene.com_x_m + scene.external_torque_y_nm
    left = (weight - moment / hand.half_span_m) / 2
    right = (weight + moment / hand.half_span_m) / 2
    normal = max(abs(left), abs(right)) / scene.friction
    return dict(shear_z_n=[left, right], min_normal_per_pad_n=normal,
                min_mean_pressure_pa=normal / hand.patch_area_m2,
                min_capacity_fraction=normal / limit,
                hand_wrench_at_midpoint=[0.,0.,weight,0.,-moment,0.],
                within_ideal_bounds=normal <= limit + 1e-12)


def inverse(hand, mass, mu, target, family, sign):
    """Solve for the parameter that uses target fraction of the normal budget."""
    if not math.isfinite(target) or not 0 < target <= 1 or sign not in (-1, 1):
        raise ValueError("invalid target or sign")
    base = Scene(mass, mu, 0.)
    load = demand(hand, base)["hand_wrench_at_midpoint"][2]
    budget = 2 * mu * hand.capacity() * target
    if family == "centered_ballast":
        return replace(base, mass_kg=budget / hand.gravity_m_s2)
    if family == "surface_change":
        return replace(base, friction=load/(2 * hand.capacity() * target))
    if budget < load:
        return None  # Cannot reduce peak demand by adding moment from zero.
    moment = sign * hand.half_span_m * (budget - load)
    if family == "eccentric_ballast":
        if abs(moment/load) >= hand.half_span_m:
            return None
        return replace(base, com_x_m=moment/load)
    if family == "external_couple":
        return replace(base, external_torque_y_nm=moment)
    raise ValueError("unknown family")


def proposals(target=.9, seed=7):
    hand, rng = Interface(), random.Random(seed)
    parent = Scene(.12, .5, 0.)
    families = ["centered_ballast", "surface_change", "eccentric_ballast", "external_couple"]
    seen = set()
    for family in families:
        sign = rng.choice([-1,1])
        for direction in ([sign, -sign] if family in families[2:] else [1]):
            x = inverse(hand, parent.mass_kg, parent.friction, target, family, direction)
            if x is None or not (.04 <= x.mass_kg <= .2 and .25 <= x.friction <= .9
                 and abs(x.com_x_m) <= .015 and abs(x.external_torque_y_nm) <= .02):
                continue
            spec = dict(interface=asdict(hand), scene=asdict(x), goal="static_hold_v1")
            key = sha256(json.dumps(spec,sort_keys=True,allow_nan=False).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            yield dict(id=key, status="proposal_only", seed=seed, mutation=family,
                       paired_reference=asdict(parent), **spec,
                       private_analytic_diagnostic=demand(hand,x),
                       required_checks=["asset realization", "reachability", "actuation",
                           "dynamic replay", "contact closure", "observable task",
                           "independent success and failure controls"])


def paired_hint_gap(trials):
    """Input is one (scenario ID, hinted success, blind success) per matched draw.
    Use only externally adjudicated outcomes. No estimate for an empty batch.
    """
    pairs = {}
    for key, hinted, blind in trials:
        if key in pairs or type(hinted) is not bool or type(blind) is not bool:
            raise ValueError("unique scenario IDs and two Boolean outcomes required")
        pairs[key] = (hinted, blind)
    if not pairs:
        raise ValueError("missing evidence")
    n = len(pairs)
    wins = sum(a and not b for a,b in pairs.values())
    losses = sum(b and not a for a,b in pairs.values())
    return dict(pairs=n, helped=wins, harmed=losses, signed_gap=(wins-losses)/n,
                blind_rate=sum(b for a,b in pairs.values())/n)


class Tests(unittest.TestCase):
    def test_center(self):
        x = demand(Interface(),Scene(.12,.5,0.))
        self.assertAlmostEqual(x["min_mean_pressure_pa"],9810.)
    def test_mirror(self):
        a,b=[demand(Interface(),Scene(.12,.5,s*.009)) for s in (-1,1)]
        self.assertEqual(a["shear_z_n"],b["shear_z_n"][::-1])
        self.assertAlmostEqual(b["hand_wrench_at_midpoint"][4],-.0105948)
    def test_overload(self):
        self.assertFalse(demand(Interface(),Scene(.12,.5,.015))["within_ideal_bounds"])
    def test_inverse_and_balance(self):
        for target in (.75,.8,.9,.99):
            group=list(proposals(target))
            self.assertEqual(len(group),6)
            self.assertEqual(len(set(r["id"] for r in group)),6)
            for row in group:
                d=row["private_analytic_diagnostic"]
                self.assertAlmostEqual(d["min_capacity_fraction"],target)
                a,b=d["shear_z_n"]
                w=d["hand_wrench_at_midpoint"]
                self.assertAlmostEqual(a+b,w[2])
                self.assertAlmostEqual(.03*(a-b),w[4])
    def test_missing(self):
        with self.assertRaises(ValueError): paired_hint_gap([])
        with self.assertRaises(ValueError): paired_hint_gap([("a",True,False)]*2)
        with self.assertRaises(ValueError): paired_hint_gap([("a",True,None)])
    def test_signed(self):
        self.assertEqual(paired_hint_gap([("x",False,True)])["signed_gap"],-1.)
    def test_bad_physics(self):
        for mu in (0.,-1.,math.nan):
            with self.assertRaises(ValueError): demand(Interface(),Scene(.1,mu,0.))
    def test_infeasible_inverse(self):
        self.assertIsNone(inverse(Interface(),.12,.5,.5,"external_couple",1))
    def test_replay(self):
        self.assertEqual(list(proposals()),list(proposals()))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",type=float,default=.9)
    parser.add_argument("--seed",type=int,default=7)
    parser.add_argument("--test",action="store_true")
    args=parser.parse_args()
    if args.test:
        unittest.main(argv=["contact_task_designer"])
    else:
        print(json.dumps(list(proposals(args.target,args.seed)),indent=2,allow_nan=False))
