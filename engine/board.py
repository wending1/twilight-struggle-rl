"""Canonical Twilight Struggle Deluxe Edition 84-country board graph."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Tuple


class Region(IntEnum):
    EUROPE = 0
    ASIA = 1
    MIDDLE_EAST = 2
    AFRICA = 3
    CENTRAL_AMERICA = 4
    SOUTH_AMERICA = 5


class Side(IntEnum):
    US = 0
    USSR = 1
    NEUTRAL = 2

    def opponent(self) -> "Side":
        if self == Side.US:
            return Side.USSR
        if self == Side.USSR:
            return Side.US
        return Side.NEUTRAL


@dataclass(frozen=True)
class CountryDef:
    idx: int
    name: str
    region: Region
    stability: int
    is_battleground: bool
    is_se_asia: bool = False
    is_west_europe: bool = False
    is_east_europe: bool = False
    adj_us: bool = False
    adj_ussr: bool = False
    # Normalized map coordinates (0..1000 x 0..560) for interactive SVG GUI
    x: int = 0
    y: int = 0


# Exact 84 countries in Twilight Struggle Deluxe Edition:
# Europe (21), Asia (15, incl. 7 SE Asia), Middle East (10),
# Africa (18), Central America (10), South America (10)
_RAW_COUNTRIES: List[Tuple] = [
    # --- EUROPE (0..20) ---
    ("Canada", Region.EUROPE, 4, False, False, True, False, True, False, 195, 118),
    ("UK", Region.EUROPE, 5, False, False, True, False, False, False, 430, 128),
    ("Norway", Region.EUROPE, 4, False, False, True, False, False, False, 492, 82),
    ("Sweden", Region.EUROPE, 4, False, False, True, False, False, False, 524, 86),
    ("Finland", Region.EUROPE, 4, False, False, True, True, False, True, 562, 82),
    ("Denmark", Region.EUROPE, 3, False, False, True, False, False, False, 495, 120),
    ("Benelux", Region.EUROPE, 3, False, False, True, False, False, False, 464, 146),
    ("France", Region.EUROPE, 3, True, False, True, False, False, False, 452, 174),
    ("Spain/Portugal", Region.EUROPE, 2, False, False, True, False, False, False, 422, 204),
    ("West Germany", Region.EUROPE, 4, True, False, True, False, False, False, 490, 154),
    ("East Germany", Region.EUROPE, 3, True, False, False, True, False, False, 520, 148),
    ("Poland", Region.EUROPE, 3, True, False, False, True, False, True, 554, 142),
    ("Czechoslovakia", Region.EUROPE, 3, False, False, False, True, False, False, 534, 168),
    ("Austria", Region.EUROPE, 4, False, False, True, True, False, False, 514, 184),
    ("Hungary", Region.EUROPE, 3, False, False, False, True, False, False, 548, 188),
    ("Italy", Region.EUROPE, 2, True, False, True, False, False, False, 492, 206),
    ("Yugoslavia", Region.EUROPE, 3, False, False, False, True, False, False, 532, 208),
    ("Romania", Region.EUROPE, 3, False, False, False, True, False, True, 578, 192),
    ("Bulgaria", Region.EUROPE, 3, False, False, False, True, False, False, 572, 214),
    ("Greece", Region.EUROPE, 2, False, False, True, False, False, False, 548, 232),
    ("Turkey", Region.EUROPE, 2, False, False, True, False, False, False, 598, 224),
    # --- ASIA (21..35) ---
    ("Afghanistan", Region.ASIA, 2, False, False, False, False, False, True, 692, 240),
    ("Pakistan", Region.ASIA, 2, True, False, False, False, False, False, 706, 272),
    ("India", Region.ASIA, 3, True, False, False, False, False, False, 738, 294),
    ("Burma", Region.ASIA, 2, False, True, False, False, False, False, 774, 304),
    ("Laos/Cambodia", Region.ASIA, 1, False, True, False, False, False, False, 804, 314),
    ("Thailand", Region.ASIA, 2, True, True, False, False, False, False, 788, 336),
    ("Vietnam", Region.ASIA, 1, False, True, False, False, False, False, 826, 330),
    ("Malaysia", Region.ASIA, 2, False, True, False, False, False, False, 796, 376),
    ("Indonesia", Region.ASIA, 1, False, True, False, False, False, False, 834, 412),
    ("Australia", Region.ASIA, 4, False, False, False, False, False, False, 878, 476),
    ("Philippines", Region.ASIA, 2, False, True, False, False, False, False, 868, 344),
    ("Taiwan", Region.ASIA, 3, False, False, False, False, False, False, 864, 292),
    ("Japan", Region.ASIA, 4, True, False, False, False, True, False, 916, 240),
    ("South Korea", Region.ASIA, 3, True, False, False, False, False, False, 874, 242),
    ("North Korea", Region.ASIA, 3, True, False, False, False, False, True, 862, 210),
    # --- MIDDLE EAST (36..45) ---
    ("Libya", Region.MIDDLE_EAST, 2, True, False, False, False, False, False, 502, 278),
    ("Egypt", Region.MIDDLE_EAST, 2, True, False, False, False, False, False, 548, 286),
    ("Israel", Region.MIDDLE_EAST, 4, True, False, False, False, False, False, 582, 276),
    ("Lebanon", Region.MIDDLE_EAST, 1, False, False, False, False, False, False, 588, 256),
    ("Syria", Region.MIDDLE_EAST, 2, False, False, False, False, False, False, 610, 250),
    ("Jordan", Region.MIDDLE_EAST, 2, False, False, False, False, False, False, 606, 286),
    ("Iraq", Region.MIDDLE_EAST, 3, True, False, False, False, False, False, 636, 266),
    ("Iran", Region.MIDDLE_EAST, 2, True, False, False, False, False, False, 666, 260),
    ("Saudi Arabia", Region.MIDDLE_EAST, 3, True, False, False, False, False, False, 632, 316),
    ("Gulf States", Region.MIDDLE_EAST, 3, False, False, False, False, False, False, 664, 304),
    # --- AFRICA (46..63) ---
    ("Morocco", Region.AFRICA, 3, False, False, False, False, False, False, 424, 266),
    ("Algeria", Region.AFRICA, 2, True, False, False, False, False, False, 456, 268),
    ("Tunisia", Region.AFRICA, 2, False, False, False, False, False, False, 480, 258),
    ("West African States", Region.AFRICA, 2, False, False, False, False, False, False, 416, 326),
    ("Saharan States", Region.AFRICA, 1, False, False, False, False, False, False, 474, 324),
    ("Ivory Coast", Region.AFRICA, 2, False, False, False, False, False, False, 444, 362),
    ("Nigeria", Region.AFRICA, 1, True, False, False, False, False, False, 482, 362),
    ("Cameroon", Region.AFRICA, 1, False, False, False, False, False, False, 508, 382),
    ("Zaire", Region.AFRICA, 1, True, False, False, False, False, False, 540, 404),
    ("Angola", Region.AFRICA, 1, True, False, False, False, False, False, 514, 442),
    ("South Africa", Region.AFRICA, 3, True, False, False, False, False, False, 536, 498),
    ("Botswana", Region.AFRICA, 2, False, False, False, False, False, False, 546, 466),
    ("Zimbabwe", Region.AFRICA, 1, False, False, False, False, False, False, 574, 454),
    ("SE African States", Region.AFRICA, 1, False, False, False, False, False, False, 602, 434),
    ("Kenya", Region.AFRICA, 2, False, False, False, False, False, False, 594, 396),
    ("Somalia", Region.AFRICA, 2, False, False, False, False, False, False, 626, 378),
    ("Ethiopia", Region.AFRICA, 1, False, False, False, False, False, False, 596, 356),
    ("Sudan", Region.AFRICA, 1, False, False, False, False, False, False, 558, 336),
    # --- CENTRAL AMERICA (64..73) ---
    ("Mexico", Region.CENTRAL_AMERICA, 2, True, False, False, False, True, False, 152, 272),
    ("Guatemala", Region.CENTRAL_AMERICA, 1, False, False, False, False, False, False, 174, 304),
    ("El Salvador", Region.CENTRAL_AMERICA, 1, False, False, False, False, False, False, 178, 328),
    ("Honduras", Region.CENTRAL_AMERICA, 2, False, False, False, False, False, False, 200, 316),
    ("Nicaragua", Region.CENTRAL_AMERICA, 1, False, False, False, False, False, False, 214, 338),
    ("Costa Rica", Region.CENTRAL_AMERICA, 3, False, False, False, False, False, False, 216, 362),
    ("Panama", Region.CENTRAL_AMERICA, 2, True, False, False, False, False, False, 240, 366),
    ("Cuba", Region.CENTRAL_AMERICA, 3, True, False, False, False, True, False, 226, 280),
    ("Haiti", Region.CENTRAL_AMERICA, 1, False, False, False, False, False, False, 256, 294),
    ("Dominican Rep.", Region.CENTRAL_AMERICA, 1, False, False, False, False, False, False, 282, 296),
    # --- SOUTH AMERICA (74..83) ---
    ("Colombia", Region.SOUTH_AMERICA, 1, False, False, False, False, False, False, 268, 386),
    ("Venezuela", Region.SOUTH_AMERICA, 2, True, False, False, False, False, False, 296, 372),
    ("Ecuador", Region.SOUTH_AMERICA, 2, False, False, False, False, False, False, 256, 414),
    ("Peru", Region.SOUTH_AMERICA, 2, False, False, False, False, False, False, 270, 444),
    ("Bolivia", Region.SOUTH_AMERICA, 2, False, False, False, False, False, False, 302, 456),
    ("Brazil", Region.SOUTH_AMERICA, 2, True, False, False, False, False, False, 344, 434),
    ("Paraguay", Region.SOUTH_AMERICA, 2, False, False, False, False, False, False, 320, 478),
    ("Uruguay", Region.SOUTH_AMERICA, 2, False, False, False, False, False, False, 340, 504),
    ("Chile", Region.SOUTH_AMERICA, 3, True, False, False, False, False, False, 286, 498),
    ("Argentina", Region.SOUTH_AMERICA, 2, True, False, False, False, False, False, 312, 520),
]

COUNTRIES: List[CountryDef] = [
    CountryDef(
        idx=i,
        name=row[0],
        region=row[1],
        stability=row[2],
        is_battleground=row[3],
        is_se_asia=row[4],
        is_west_europe=row[5],
        is_east_europe=row[6],
        adj_us=row[7],
        adj_ussr=row[8],
        x=row[9],
        y=row[10],
    )
    for i, row in enumerate(_RAW_COUNTRIES)
]

NUM_COUNTRIES = len(COUNTRIES)
assert NUM_COUNTRIES == 84, f"Expected 84 countries, got {NUM_COUNTRIES}"

COUNTRY_BY_NAME: Dict[str, int] = {c.name: c.idx for c in COUNTRIES}

# Undirected adjacency pairs (canonical Twilight Struggle Deluxe board)
_RAW_EDGES: List[Tuple[str, str]] = [
    # Europe
    ("Canada", "UK"),
    ("UK", "Norway"),
    ("UK", "Benelux"),
    ("UK", "France"),
    ("Norway", "Sweden"),
    ("Sweden", "Finland"),
    ("Sweden", "Denmark"),
    ("Denmark", "West Germany"),
    ("Benelux", "West Germany"),
    ("France", "Spain/Portugal"),
    ("France", "West Germany"),
    ("France", "Italy"),
    ("France", "Algeria"),
    ("Spain/Portugal", "Italy"),
    ("Spain/Portugal", "Morocco"),
    ("West Germany", "East Germany"),
    ("West Germany", "Austria"),
    ("East Germany", "Poland"),
    ("East Germany", "Czechoslovakia"),
    ("East Germany", "Austria"),
    ("Poland", "Czechoslovakia"),
    ("Czechoslovakia", "Hungary"),
    ("Austria", "Hungary"),
    ("Austria", "Italy"),
    ("Italy", "Yugoslavia"),
    ("Italy", "Greece"),
    ("Hungary", "Yugoslavia"),
    ("Hungary", "Romania"),
    ("Yugoslavia", "Romania"),
    ("Yugoslavia", "Greece"),
    ("Romania", "Turkey"),
    ("Bulgaria", "Greece"),
    ("Bulgaria", "Turkey"),
    ("Greece", "Turkey"),
    ("Turkey", "Syria"),
    # Middle East
    ("Syria", "Lebanon"),
    ("Syria", "Israel"),
    ("Lebanon", "Israel"),
    ("Lebanon", "Jordan"),
    ("Israel", "Jordan"),
    ("Israel", "Egypt"),
    ("Jordan", "Iraq"),
    ("Jordan", "Saudi Arabia"),
    ("Iraq", "Iran"),
    ("Iraq", "Saudi Arabia"),
    ("Iraq", "Gulf States"),
    ("Iran", "Afghanistan"),
    ("Iran", "Pakistan"),
    ("Saudi Arabia", "Gulf States"),
    ("Egypt", "Libya"),
    ("Egypt", "Sudan"),
    ("Libya", "Tunisia"),
    # Asia
    ("Afghanistan", "Pakistan"),
    ("Pakistan", "India"),
    ("India", "Burma"),
    ("Burma", "Laos/Cambodia"),
    ("Laos/Cambodia", "Thailand"),
    ("Laos/Cambodia", "Vietnam"),
    ("Thailand", "Vietnam"),
    ("Thailand", "Malaysia"),
    ("Malaysia", "Indonesia"),
    ("Malaysia", "Australia"),
    ("Indonesia", "Philippines"),
    ("Philippines", "Japan"),
    ("Japan", "Taiwan"),
    ("Japan", "South Korea"),
    ("Taiwan", "South Korea"),
    ("South Korea", "North Korea"),
    # Africa
    ("Morocco", "Algeria"),
    ("Morocco", "West African States"),
    ("Algeria", "Tunisia"),
    ("Algeria", "Saharan States"),
    ("West African States", "Ivory Coast"),
    ("Saharan States", "Nigeria"),
    ("Ivory Coast", "Nigeria"),
    ("Nigeria", "Cameroon"),
    ("Cameroon", "Zaire"),
    ("Zaire", "Angola"),
    ("Zaire", "Zimbabwe"),
    ("Angola", "South Africa"),
    ("Angola", "Botswana"),
    ("South Africa", "Botswana"),
    ("Botswana", "Zimbabwe"),
    ("Zimbabwe", "SE African States"),
    ("SE African States", "Kenya"),
    ("Kenya", "Somalia"),
    ("Somalia", "Ethiopia"),
    ("Ethiopia", "Sudan"),
    # Central America
    ("Mexico", "Guatemala"),
    ("Guatemala", "El Salvador"),
    ("Guatemala", "Honduras"),
    ("El Salvador", "Honduras"),
    ("Honduras", "Nicaragua"),
    ("Honduras", "Costa Rica"),
    ("Nicaragua", "Costa Rica"),
    ("Nicaragua", "Cuba"),
    ("Costa Rica", "Panama"),
    ("Panama", "Colombia"),
    ("Cuba", "Haiti"),
    ("Haiti", "Dominican Rep."),
    # South America
    ("Colombia", "Venezuela"),
    ("Colombia", "Ecuador"),
    ("Venezuela", "Brazil"),
    ("Ecuador", "Peru"),
    ("Peru", "Bolivia"),
    ("Peru", "Chile"),
    ("Bolivia", "Paraguay"),
    ("Brazil", "Uruguay"),
    ("Paraguay", "Uruguay"),
    ("Paraguay", "Argentina"),
    ("Uruguay", "Argentina"),
    ("Chile", "Argentina"),
]

ADJACENCY: List[List[int]] = [[] for _ in range(NUM_COUNTRIES)]
for _u_name, _v_name in _RAW_EDGES:
    _u = COUNTRY_BY_NAME[_u_name]
    _v = COUNTRY_BY_NAME[_v_name]
    if _v not in ADJACENCY[_u]:
        ADJACENCY[_u].append(_v)
    if _u not in ADJACENCY[_v]:
        ADJACENCY[_v].append(_u)

REGION_COUNTRIES: Dict[Region, List[int]] = {
    r: [c.idx for c in COUNTRIES if c.region == r] for r in Region
}
SE_ASIA_COUNTRIES: List[int] = [c.idx for c in COUNTRIES if c.is_se_asia]
WEST_EUROPE_COUNTRIES: List[int] = [c.idx for c in COUNTRIES if c.is_west_europe]
EAST_EUROPE_COUNTRIES: List[int] = [c.idx for c in COUNTRIES if c.is_east_europe]

# Region scoring table: (Presence, Domination, Control) VP values
# Europe Control = 999 sentinel (instant victory!)
REGION_SCORING_VP: Dict[Region, Tuple[int, int, int]] = {
    Region.EUROPE: (3, 7, 999),
    Region.ASIA: (3, 7, 9),
    Region.MIDDLE_EAST: (3, 5, 7),
    Region.AFRICA: (1, 4, 6),
    Region.CENTRAL_AMERICA: (1, 3, 5),
    Region.SOUTH_AMERICA: (2, 5, 6),
}

# Initial base influence (before setup placements and US +2 handicap)
INITIAL_US_INFLUENCE: Dict[str, int] = {
    "Canada": 2,
    "Iran": 1,
    "Israel": 1,
    "Japan": 1,
    "Australia": 4,
    "Philippines": 1,
    "South Korea": 1,
    "Panama": 1,
    "South Africa": 1,
    "UK": 5,
}

INITIAL_USSR_INFLUENCE: Dict[str, int] = {
    "Syria": 1,
    "Iraq": 1,
    "North Korea": 3,
    "East Germany": 3,
    "Finland": 1,
}
