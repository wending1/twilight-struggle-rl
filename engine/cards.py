"""Canonical 110-card Twilight Struggle Deluxe Edition + Optional Cards catalog."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional

from engine.board import Region, Side


class Era(IntEnum):
    EARLY_WAR = 0
    MID_WAR = 1
    LATE_WAR = 2


@dataclass(frozen=True)
class CardDef:
    idx: int           # 0..109 (canonical card_number - 1)
    card_num: int      # 1..110 (official Twilight Struggle Deluxe numbering)
    name: str
    era: Era
    side: Side
    ops: int
    is_scoring: bool = False
    remove_after_event: bool = False  # starred (*) cards
    is_optional: bool = False         # cards #104..#110
    scoring_region: Optional[Region] = None
    is_se_asia_scoring: bool = False
    defcon_suicide_risk: bool = False  # opponent event can drop DEFCON / cause suicide
    text: str = ""


# All 110 cards from Twilight Struggle Deluxe Edition (including 7 optional cards)
_RAW_CARDS = [
    # --- EARLY WAR (1..35) ---
    (1, "Asia Scoring", Era.EARLY_WAR, Side.NEUTRAL, 0, True, False, False, Region.ASIA, False, False,
     "Score Asia: Presence 3, Domination 7, Control 9; +1 per BG, +1 per adj to opp superpower."),
    (2, "Europe Scoring", Era.EARLY_WAR, Side.NEUTRAL, 0, True, False, False, Region.EUROPE, False, False,
     "Score Europe: Presence 3, Domination 7, Control = Instant Victory; +1 per BG/adj."),
    (3, "Middle East Scoring", Era.EARLY_WAR, Side.NEUTRAL, 0, True, False, False, Region.MIDDLE_EAST, False, False,
     "Score Middle East: Presence 3, Domination 5, Control 7; +1 per BG/adj."),
    (4, "Duck and Cover", Era.EARLY_WAR, Side.US, 3, False, False, False, None, False, True,
     "Degrade DEFCON by 1. US receives VP equal to 5 minus current DEFCON."),
    (5, "Five Year Plan", Era.EARLY_WAR, Side.US, 3, False, False, False, None, False, True,
     "USSR randomly discards a card; if it is a US event, the event triggers immediately."),
    (6, "The China Card", Era.EARLY_WAR, Side.NEUTRAL, 4, False, False, False, None, False, False,
     "+1 Ops if all Ops spent in Asia. Hand face-down to opponent after play. +1 VP at Final Scoring."),
    (7, "Socialist Governments", Era.EARLY_WAR, Side.USSR, 3, False, False, False, None, False, False,
     "Remove 3 US influence from Western Europe (max 2 per country). Prevented by Iron Lady."),
    (8, "Fidel", Era.EARLY_WAR, Side.USSR, 2, False, True, False, None, False, False,
     "Remove all US influence in Cuba. Add USSR influence in Cuba sufficient for Control."),
    (9, "Vietnam Revolts", Era.EARLY_WAR, Side.USSR, 2, False, True, False, None, False, False,
     "Add 2 USSR influence in Vietnam. For rest of turn, USSR gets +1 Ops if all Ops spent in SE Asia."),
    (10, "Blockade", Era.EARLY_WAR, Side.USSR, 1, False, True, False, None, False, False,
     "Unless US discards a card with Ops >= 3, remove all US influence in West Germany."),
    (11, "Korean War", Era.EARLY_WAR, Side.USSR, 2, False, True, False, None, False, False,
     "North Korea invades South Korea: roll die (-1 per US-controlled adj); 4-6 gives USSR 2 VP & replaces US inf."),
    (12, "Romanian Abdication", Era.EARLY_WAR, Side.USSR, 1, False, True, False, None, False, False,
     "Remove all US influence in Romania. Add USSR influence in Romania sufficient for Control."),
    (13, "Arab-Israeli War", Era.EARLY_WAR, Side.USSR, 2, False, False, False, None, False, False,
     "Pan-Arab coalition invades Israel: roll die (-1 for Israel & each US-controlled adj); 4-6 gives USSR 2 VP & replaces inf."),
    (14, "Comecon", Era.EARLY_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "Add 1 USSR influence to each of 4 non-US-controlled Eastern European countries."),
    (15, "Nasser", Era.EARLY_WAR, Side.USSR, 1, False, True, False, None, False, False,
     "Add 2 USSR influence in Egypt; remove half (rounded up) of US influence in Egypt."),
    (16, "Warsaw Pact Formed", Era.EARLY_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "Remove all US inf in 4 EE countries OR add 5 USSR inf in EE (max 2/country). Enables NATO."),
    (17, "De Gaulle Leads France", Era.EARLY_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "Remove 2 US influence in France; add 1 USSR influence in France. Cancels NATO in France."),
    (18, "Captured Nazi Scientist", Era.EARLY_WAR, Side.NEUTRAL, 1, False, True, False, None, False, False,
     "Advance phasing player's Space Race marker by 1 space."),
    (19, "Truman Doctrine", Era.EARLY_WAR, Side.US, 1, False, True, False, None, False, False,
     "Remove all USSR influence from one uncontrolled country in Europe."),
    (20, "Olympic Games", Era.EARLY_WAR, Side.NEUTRAL, 2, False, False, False, None, False, True,
     "Opponent participates (both roll, sponsor +2, winner gets 2 VP) or boycotts (DEFCON -1, sponsor conducts 4 Ops)."),
    (21, "NATO", Era.EARLY_WAR, Side.US, 4, False, True, False, None, False, False,
     "Requires Marshall Plan or Warsaw Pact. USSR cannot coup or realign US-controlled Europe countries."),
    (22, "Independent Reds", Era.EARLY_WAR, Side.US, 2, False, True, False, None, False, False,
     "Add US influence to match USSR influence in one of Yugoslavia, Romania, Bulgaria, Hungary, or Czechoslovakia."),
    (23, "Marshall Plan", Era.EARLY_WAR, Side.US, 4, False, True, False, None, False, False,
     "Add 1 US influence in each of 7 non-USSR-controlled Western European countries. Enables NATO."),
    (24, "Indo-Pakistani War", Era.EARLY_WAR, Side.NEUTRAL, 2, False, False, False, None, False, False,
     "India invades Pakistan or vice versa: roll die (-1 per opp-controlled adj); 4-6 gives 2 VP & replaces inf."),
    (25, "Containment", Era.EARLY_WAR, Side.US, 3, False, True, False, None, False, False,
     "All Operations cards played by US for rest of turn receive +1 Ops (max 4)."),
    (26, "CIA Created", Era.EARLY_WAR, Side.US, 1, False, True, False, None, False, True,
     "USSR reveals hand for rest of turn. US may conduct a 1-Op action immediately."),
    (27, "US/Japan Mutual Defense Pact", Era.EARLY_WAR, Side.US, 4, False, True, False, None, False, False,
     "US adds influence in Japan for Control. USSR cannot coup or realign Japan."),
    (28, "Suez Crisis", Era.EARLY_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "Remove 4 US influence total from France, UK, and Israel (max 2 per country)."),
    (29, "East European Unrest", Era.EARLY_WAR, Side.US, 3, False, False, False, None, False, False,
     "Remove 1 USSR influence from 3 Eastern European countries (2 each in Late War)."),
    (30, "Decolonization", Era.EARLY_WAR, Side.USSR, 2, False, False, False, None, False, False,
     "Add 1 USSR influence to each of 4 countries in Africa and/or Southeast Asia."),
    (31, "Red Scare/Purge", Era.EARLY_WAR, Side.NEUTRAL, 4, False, False, False, None, False, False,
     "All Operations cards played by opponent for rest of turn receive -1 Ops (min 1)."),
    (32, "UN Intervention", Era.EARLY_WAR, Side.NEUTRAL, 1, False, False, False, None, False, False,
     "Play with an opponent's event card to use its Ops without triggering the opponent's event."),
    (33, "De-Stalinization", Era.EARLY_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "Reallocate up to 4 USSR influence to non-US-controlled countries (max 2 per country)."),
    (34, "Nuclear Test Ban", Era.EARLY_WAR, Side.NEUTRAL, 4, False, False, False, None, False, False,
     "Phasing player gains VP equal to current DEFCON minus 2, then improves DEFCON by 2."),
    (35, "Formosan Resolution", Era.EARLY_WAR, Side.US, 2, False, True, False, None, False, False,
     "Taiwan counts as an Asia Battleground if US controls it when Asia is scored."),
    # --- MID WAR (36..81) ---
    (36, "Brush War", Era.MID_WAR, Side.NEUTRAL, 3, False, False, False, None, False, False,
     "Attack any stability 1-2 country (NATO exempt): roll die (-1 per opp-controlled adj); 3-6 gives 1 VP & replaces inf."),
    (37, "Central America Scoring", Era.MID_WAR, Side.NEUTRAL, 0, True, False, False, Region.CENTRAL_AMERICA, False, False,
     "Score Central America: Presence 1, Domination 3, Control 5; +1 per BG/adj."),
    (38, "Southeast Asia Scoring", Era.MID_WAR, Side.NEUTRAL, 0, True, True, False, Region.ASIA, True, False,
     "Score SE Asia: +1 VP per country controlled in SE Asia (+2 for Thailand). Removed after scoring."),
    (39, "Arms Race", Era.MID_WAR, Side.NEUTRAL, 3, False, False, False, None, False, False,
     "If phasing player has higher MilOps than opponent: +1 VP (+3 VP if also >= required DEFCON MilOps)."),
    (40, "Cuban Missile Crisis", Era.MID_WAR, Side.NEUTRAL, 3, False, True, False, None, False, True,
     "Set DEFCON to 2. Any coup by opponent this turn causes opponent to lose unless they remove 2 inf in W.Ger/Turkey or Cuba."),
    (41, "Nuclear Subs", Era.MID_WAR, Side.US, 2, False, True, False, None, False, False,
     "US coups in Battleground countries do not degrade DEFCON for the rest of this turn."),
    (42, "Quagmire", Era.MID_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "On next ARs, US must discard a 2+ Ops card and roll 1-4 to escape; cancels NORAD."),
    (43, "SALT Negotiations", Era.MID_WAR, Side.NEUTRAL, 3, False, True, False, None, False, False,
     "Improve DEFCON by 2. -1 to all coup rolls rest of turn. Retrieve 1 non-scoring card from discard."),
    (44, "Bear Trap", Era.MID_WAR, Side.US, 3, False, True, False, None, False, False,
     "On next ARs, USSR must discard a 2+ Ops card and roll 1-4 to escape."),
    (45, "Summit", Era.MID_WAR, Side.NEUTRAL, 1, False, False, False, None, False, True,
     "Both roll (+1 per region dominated/controlled). Winner gets 2 VP and may shift DEFCON by 1."),
    (46, "How I Learned to Stop Worrying", Era.MID_WAR, Side.NEUTRAL, 2, False, True, False, None, False, True,
     "Set DEFCON to any level desired; phasing player gains +5 MilOps."),
    (47, "Junta", Era.MID_WAR, Side.NEUTRAL, 2, False, False, False, None, False, False,
     "Add 2 influence to one country in Central or South America; may make a free 2-Op coup or realignment there."),
    (48, "Kitchen Debates", Era.MID_WAR, Side.US, 1, False, True, False, None, False, False,
     "If US controls more Battleground countries than USSR, US gains 2 VP."),
    (49, "Missile Envy", Era.MID_WAR, Side.NEUTRAL, 2, False, False, False, None, False, True,
     "Exchange this card for opponent's highest-Ops card; play it immediately. Opponent must play Missile Envy next AR."),
    (50, "We Will Bury You", Era.MID_WAR, Side.USSR, 4, False, True, False, None, False, True,
     "Degrade DEFCON by 1. Unless UN Intervention is played as event on US's next AR, USSR gains 3 VP."),
    (51, "Brezhnev Doctrine", Era.MID_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "All Operations cards played by USSR for rest of turn receive +1 Ops (max 4)."),
    (52, "Portuguese Empire Crumbles", Era.MID_WAR, Side.USSR, 2, False, True, False, None, False, False,
     "Add 2 USSR influence in Angola and 2 USSR influence in SE African States."),
    (53, "South African Unrest", Era.MID_WAR, Side.USSR, 2, False, False, False, None, False, False,
     "USSR adds 2 inf in South Africa, OR 1 inf in South Africa and 2 inf in adjacent countries."),
    (54, "Allende", Era.MID_WAR, Side.USSR, 1, False, True, False, None, False, False,
     "Add 2 USSR influence in Chile."),
    (55, "Willy Brandt", Era.MID_WAR, Side.USSR, 2, False, True, False, None, False, False,
     "USSR gains 1 VP and adds 1 USSR inf in West Germany. Cancels NATO in W.Germany until Tear Down This Wall."),
    (56, "Muslim Revolution", Era.MID_WAR, Side.USSR, 4, False, False, False, None, False, False,
     "Remove all US inf from 2 of: Sudan, Iran, Iraq, Egypt, Libya, Saudi Arabia, Syria, Jordan."),
    (57, "ABM Treaty", Era.MID_WAR, Side.NEUTRAL, 4, False, False, False, None, False, False,
     "Improve DEFCON by 1, then conduct 4 Ops as if playing a 4-Op card."),
    (58, "Cultural Revolution", Era.MID_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "If US has China Card, USSR claims it face-up; if USSR already has it, USSR gains 1 VP."),
    (59, "Flower Power", Era.MID_WAR, Side.USSR, 4, False, True, False, None, False, False,
     "USSR gains 2 VP for every subsequent US-played War card (cancelled by An Evil Empire)."),
    (60, "U2 Incident", Era.MID_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "USSR gains 1 VP; if UN Intervention is played later this turn, USSR gains 1 VP."),
    (61, "OPEC", Era.MID_WAR, Side.USSR, 3, False, False, False, None, False, False,
     "USSR gains 1 VP per controlled country among Egypt, Iran, Libya, Saudi Arabia, Iraq, Gulf States, Venezuela."),
    (62, "Lone Gunman", Era.MID_WAR, Side.USSR, 1, False, True, False, None, False, True,
     "US reveals hand. USSR may conduct a 1-Op action immediately."),
    (63, "Colonial Rear Guards", Era.MID_WAR, Side.US, 2, False, False, False, None, False, False,
     "Add 1 US influence to each of 4 countries in Africa and/or Southeast Asia."),
    (64, "Panama Canal Returned", Era.MID_WAR, Side.US, 1, False, True, False, None, False, False,
     "Add 1 US influence in Panama, Costa Rica, and Venezuela."),
    (65, "Camp David Accords", Era.MID_WAR, Side.US, 2, False, True, False, None, False, False,
     "US gains 1 VP; add 1 US inf in Israel, Jordan, Egypt. Arab-Israeli War can no longer be played."),
    (66, "Puppet Governments", Era.MID_WAR, Side.US, 2, False, True, False, None, False, False,
     "US adds 1 influence to each of 3 countries that currently have zero influence from either side."),
    (67, "Grain Sales to Soviets", Era.MID_WAR, Side.US, 2, False, False, False, None, False, True,
     "US randomly picks a card from USSR hand; may play it immediately or return it and conduct 2 Ops."),
    (68, "John Paul II Elected Pope", Era.MID_WAR, Side.US, 2, False, True, False, None, False, False,
     "Remove 2 USSR inf in Poland and add 1 US inf in Poland. Enables Solidarity."),
    (69, "Latin American Death Squads", Era.MID_WAR, Side.NEUTRAL, 2, False, False, False, None, False, False,
     "For rest of turn, phasing player gets +1 to coups in Central/South America; opponent gets -1."),
    (70, "OAS Founded", Era.MID_WAR, Side.US, 1, False, True, False, None, False, False,
     "Add 2 US influence anywhere in Central or South America."),
    (71, "Nixon Plays the China Card", Era.MID_WAR, Side.US, 2, False, True, False, None, False, False,
     "If USSR has China Card, US claims it face-down; if US already has it, US gains 2 VP."),
    (72, "Sadat Expels Soviets", Era.MID_WAR, Side.US, 1, False, True, False, None, False, False,
     "Remove all USSR influence in Egypt; add 1 US influence in Egypt."),
    (73, "Shuttle Diplomacy", Era.MID_WAR, Side.US, 3, False, False, False, None, False, False,
     "Next Middle East or Asia scoring subtracts 1 USSR Battleground from USSR's count."),
    (74, "The Voice of America", Era.MID_WAR, Side.US, 2, False, False, False, None, False, False,
     "Remove 4 USSR influence from non-European countries (max 2 per country)."),
    (75, "Liberation Theology", Era.MID_WAR, Side.USSR, 2, False, False, False, None, False, False,
     "Add 3 USSR influence in Central America (max 2 per country)."),
    (76, "Ussuri River Skirmish", Era.MID_WAR, Side.US, 3, False, True, False, None, False, False,
     "If USSR has China Card, US claims it face-up; else US adds 4 inf in Asia (max 2/country)."),
    (77, "Ask Not What Your Country Can Do", Era.MID_WAR, Side.US, 3, False, True, False, None, False, False,
     "US may discard any number of cards from hand and draw replacements."),
    (78, "Alliance for Progress", Era.MID_WAR, Side.US, 3, False, True, False, None, False, False,
     "US gains 1 VP for each US-controlled Battleground in Central and South America."),
    (79, "Africa Scoring", Era.MID_WAR, Side.NEUTRAL, 0, True, False, False, Region.AFRICA, False, False,
     "Score Africa: Presence 1, Domination 4, Control 6; +1 per BG."),
    (80, "One Small Step...", Era.MID_WAR, Side.NEUTRAL, 2, False, False, False, None, False, False,
     "If behind on Space Race, advance 2 spaces (gain VP on second space only)."),
    (81, "South America Scoring", Era.MID_WAR, Side.NEUTRAL, 0, True, False, False, Region.SOUTH_AMERICA, False, False,
     "Score South America: Presence 2, Domination 5, Control 6; +1 per BG."),
    # --- LATE WAR (82..103) ---
    (82, "Iranian Hostage Crisis", Era.LATE_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "Remove all US inf in Iran; add 2 USSR inf in Iran. Doubles Terrorism to 2 cards if active."),
    (83, "The Iron Lady", Era.LATE_WAR, Side.US, 3, False, True, False, None, False, False,
     "Add 1 USSR inf in Argentina, remove all USSR inf in UK, US gains 1 VP. Cancels Socialist Governments."),
    (84, "Reagan Bombs Libya", Era.LATE_WAR, Side.US, 2, False, True, False, None, False, False,
     "US gains 1 VP for every 2 USSR influence in Libya."),
    (85, "Star Wars", Era.LATE_WAR, Side.US, 2, False, True, False, None, False, True,
     "If US is ahead on Space Race, look through discard pile and immediately trigger any non-scoring event."),
    (86, "North Sea Oil", Era.LATE_WAR, Side.US, 3, False, True, False, None, False, False,
     "US may play 8 Action Rounds this turn. Prevents OPEC for rest of game."),
    (87, "The Reformer", Era.LATE_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "Add 4 USSR inf in Europe (6 if USSR ahead in VP, max 2/country). USSR can no longer coup in Europe."),
    (88, "Marine Barracks Bombing", Era.LATE_WAR, Side.USSR, 2, False, True, False, None, False, False,
     "Remove all US inf in Lebanon and 2 additional US inf anywhere in Middle East."),
    (89, "Soviets Shoot Down KAL-007", Era.LATE_WAR, Side.US, 4, False, True, False, None, False, True,
     "Degrade DEFCON by 1; US gains 2 VP. If US controls South Korea, US may place inf or realign using 4 Ops."),
    (90, "Glasnost", Era.LATE_WAR, Side.USSR, 4, False, True, False, None, False, False,
     "Improve DEFCON by 1; USSR gains 2 VP. If The Reformer was played, USSR may place inf or realign using 4 Ops."),
    (91, "Ortega Elected in Nicaragua", Era.LATE_WAR, Side.USSR, 2, False, True, False, None, False, True,
     "Remove all US inf in Nicaragua; USSR may make a free 2-Op coup in an adjacent country."),
    (92, "Terrorism", Era.LATE_WAR, Side.NEUTRAL, 2, False, False, False, None, False, False,
     "Opponent randomly discards 1 card (2 cards if US and Iranian Hostage Crisis is active)."),
    (93, "Iran-Contra Scandal", Era.LATE_WAR, Side.USSR, 2, False, True, False, None, False, False,
     "All US Realignment rolls receive -1 for the rest of this turn."),
    (94, "Chernobyl", Era.LATE_WAR, Side.US, 3, False, True, False, None, False, False,
     "Designate a region; USSR may not place influence using Ops in that region for rest of turn."),
    (95, "Latin American Debt Crisis", Era.LATE_WAR, Side.USSR, 2, False, False, False, None, False, False,
     "Unless US discards a 3+ Ops card, double USSR influence in 2 South American countries."),
    (96, "Tear Down This Wall", Era.LATE_WAR, Side.US, 3, False, True, False, None, False, True,
     "Add 3 US inf in East Germany; free 3-Op coup or realignment in Europe. Cancels Willy Brandt."),
    (97, "An Evil Empire", Era.LATE_WAR, Side.US, 3, False, True, False, None, False, False,
     "US gains 1 VP. Cancels/prevents Flower Power."),
    (98, "Aldrich Ames Remix", Era.LATE_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "US reveals hand for rest of turn; USSR discards 1 card from US hand."),
    (99, "Pershing II Deployed", Era.LATE_WAR, Side.USSR, 3, False, True, False, None, False, False,
     "USSR gains 1 VP; remove 1 US inf from 3 Western European countries."),
    (100, "Wargames", Era.LATE_WAR, Side.NEUTRAL, 4, False, True, False, None, False, False,
     "If DEFCON is 2, phasing player may give opponent 6 VP and immediately end the game!"),
    (101, "Solidarity", Era.LATE_WAR, Side.US, 2, False, True, False, None, False, False,
     "Requires John Paul II. Add 3 US influence in Poland."),
    (102, "Iran-Iraq War", Era.LATE_WAR, Side.NEUTRAL, 2, False, True, False, None, False, False,
     "Iran invades Iraq or vice versa: roll die (-1 per opp-controlled adj); 4-6 gives 2 VP & replaces inf."),
    (103, "Defectors", Era.EARLY_WAR, Side.US, 2, False, False, False, None, False, False,
     "Play in Headline to cancel USSR Headline event. If played by USSR in AR, US gains 1 VP."),
    # --- OPTIONAL CARDS (104..110) ---
    (104, "The Cambridge Five", Era.EARLY_WAR, Side.USSR, 2, False, False, True, None, False, False,
     "US reveals all Scoring cards in hand; USSR adds 1 inf in one revealed region (not usable in Late War)."),
    (105, "Special Relationship", Era.EARLY_WAR, Side.US, 2, False, False, True, None, False, False,
     "If US controls UK: add 1 US inf adj to UK (if NATO active: add 2 US inf in W.Europe + 2 VP)."),
    (106, "NORAD", Era.EARLY_WAR, Side.US, 3, False, True, True, None, False, False,
     "If US controls Canada and DEFCON drops to 2 during AR, US may add 1 inf in a country with US inf."),
    (107, "Che", Era.MID_WAR, Side.USSR, 3, False, False, True, None, False, False,
     "USSR may perform a 3-Op coup in a non-BG in C.America/S.America/Africa; if it removes US inf, perform a second."),
    (108, "Our Man in Tehran", Era.MID_WAR, Side.US, 2, False, True, True, None, False, False,
     "If US controls at least one Middle East country, peek top 5 cards of draw pile and discard any."),
    (109, "Yuri and Samantha", Era.LATE_WAR, Side.USSR, 2, False, True, True, None, False, False,
     "USSR gains 1 VP for every US coup performed for the rest of this turn."),
    (110, "AWACS Sale to Saudis", Era.LATE_WAR, Side.US, 3, False, True, True, None, False, False,
     "Add 2 US influence in Saudi Arabia. Prevents Muslim Revolution for rest of game."),
]

CARDS: List[CardDef] = [
    CardDef(
        idx=row[0] - 1,
        card_num=row[0],
        name=row[1],
        era=row[2],
        side=row[3],
        ops=row[4],
        is_scoring=row[5],
        remove_after_event=row[6],
        is_optional=row[7],
        scoring_region=row[8],
        is_se_asia_scoring=row[9],
        defcon_suicide_risk=row[10],
        text=row[11],
    )
    for row in _RAW_CARDS
]

NUM_CARDS = len(CARDS)
assert NUM_CARDS == 110, f"Expected 110 cards, got {NUM_CARDS}"
# Ensure card_num == idx + 1 for every entry
assert all(c.idx == c.card_num - 1 for c in CARDS), "Card indexing mismatch"

CHINA_CARD_IDX = 5  # Card #6
CARD_BY_NAME: Dict[str, int] = {c.name: c.idx for c in CARDS}

EARLY_WAR_DECK_IDS: List[int] = [
    c.idx for c in CARDS if c.era == Era.EARLY_WAR and c.idx != CHINA_CARD_IDX
]
MID_WAR_DECK_IDS: List[int] = [
    c.idx for c in CARDS if c.era == Era.MID_WAR
]
LATE_WAR_DECK_IDS: List[int] = [
    c.idx for c in CARDS if c.era == Era.LATE_WAR
]
SCORING_CARD_IDS: List[int] = [c.idx for c in CARDS if c.is_scoring]
