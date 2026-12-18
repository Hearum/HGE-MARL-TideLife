/*
 * StS2-Real: Authentic Slay the Spire 2 Multi-Agent Co-op Engine (C++/OpenMP)
 *
 * ZERO artificial "vampire/curse" gimmicks! 100% authentic Slay the Spire 2 Co-op depth:
 *  1. Multi-Enemy Encounters (2-3 simultaneous enemies with distinct roles: Glass-Cannon Assassin,
 *     Hexer Mage applying Weak/Buffs, Tanky Elite / Two-Phase Boss with Adds!).
 *  2. 20 authentic cards with UPGRADED (+) versions, Power cards (permanent battle-long effects),
 *     Exhaust cards, AoE cards, Poison/Catalyst, Strength/Vulnerable/HeavyBlade, Weak/Block, Channel/Draw.
 *  3. Authentic 4-Phase Tower Climb (8 floors):
 *       - Phase 0 (Combat): Multi-card turns (3E, draw 4, real draw/discard/exhaust/reshuffle),
 *                           target specific Enemy (0..2) OR target specific Teammate (1..3).
 *       - Phase 1 (Post-Floor 3-Card Draft + SKIP to keep deck thin!).
 *       - Phase 2 (Campfire, after Floors 2, 4, 6): Rest (+14 HP) / Smith own card (+) / Smith Teammate's core card (+)!
 *       - Phase 3 (Authentic Unique Relic Offering, after Floors 1, 3, 5):
 *           6 distinct real StS2 relics (Snecko Skull, Vajra, Anchor, Happy Flower, Shuriken, Twisted Funnel)
 *           — NO artificial curses! Value depends purely on matching the relic's true effect to the right teammate's
 *           hidden build & selfish personality!
 *  4. Real Mixed-Motive Selfish Personalities (all normal players, NO villains!):
 *       - Cautious (HP-obsessed), Greedy-DPS (damage/kill-chaser), Engine-Builder (slow scaler), Altruistic (synergy).
 */
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

using std::max;
using std::min;
using U = uint32_t;

inline U rnd(U z) {
    z ^= z >> 16;
    z *= 0x7feb352du;
    z ^= z >> 15;
    z *= 0x846ca68bu;
    return z ^ (z >> 16);
}
inline float u01(U z) { return (rnd(z) >> 8) * (1.f / 16777216.f); }

constexpr int N_CARDS   = 20;
constexpr int N_RELICS  = 6;
constexpr int MAX_DECK  = 24;
constexpr int HAND_SZ   = 4;
constexpr int MAX_ENEM  = 3;
constexpr int N_ACT     = 33;
// Action layout (33 discrete actions):
//  Phase 0 (Combat):
//    0..3   : play untargeted card in hand slot h (AoE, Power, self-block, self-draw)
//    4..15  : play enemy-targeted card in slot h on enemy e (4 + 3*h + e)
//    16..27 : play ally-targeted card in slot h on relative teammate r in 1..3 (16 + 3*h + (r-1))
//    28     : End Turn
//  Phase 1 (3-Card Draft): 0, 1, 2 = pick card; 28 = SKIP
//  Phase 2 (Campfire):     28 = Rest (+14 HP self); 29 = Smith own card; 30, 31, 32 = Smith teammate 1/2/3's card!
//  Phase 3 (Unique Relic): 29 = Keep relic for self; 30, 31, 32 = Give relic to teammate 1/2/3!

constexpr int D_OBS     = 320;
constexpr int D_PRIV    = 80; // 4 seats x 20 privileged features (ego-aligned, training-only!)
constexpr int N_FLOORS  = 8;
constexpr int MAX_TURNS = 7;
static int g_threads    = 8;

// Card target mode: 0 = untargeted, 1 = single enemy, 2 = single ally
// 0:Strike(1,E), 1:Defend(1,U), 2:DeadlyPoison(1,E), 3:NoxiousFumes(1,U,Pwr), 4:Catalyst(1,E,Exh),
// 5:BouncingFlask/Nova(2,U,AoE), 6:Inflame(1,U,Pwr), 7:Bash(1,E), 8:HeavyBlade(2,E), 9:Whirlwind(2,U,AoE),
// 10:Metallicize(1,U,Pwr), 11:Shockwave(1,U,AoE), 12:AegisCover(1,A), 13:BarricadeRally(2,U),
// 14:EnergyChannel(1,A), 15:TacticalPass(1,A), 16:Meditate(0,U), 17:Finisher(1,E),
// 18:Bite/Drain(1,E), 19:PanicButton(0,U,Exh)
constexpr int CARD_COST[N_CARDS]  = { 1, 1, 1, 1, 1, 2, 1, 1, 2, 2, 1, 1, 1, 2, 1, 1, 0, 1, 1, 0 };
constexpr int CARD_TGT[N_CARDS]   = { 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 2, 0, 2, 2, 0, 1, 1, 0 };
constexpr bool CARD_EXH[N_CARDS]  = { 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
constexpr bool CARD_PWR[N_CARDS]  = { 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 };

constexpr float F_BASE[8] = { 1.5f, 2.5f, 4.5f, 4.5f, 7.5f, 8.0f, 12.5f, 21.0f }; // Total clear base = 62.0

struct CardInst {
    int8_t id;
    int8_t upg; // 0 = base, 1 = upgraded (+)
};

struct Deck {
    CardInst cards[MAX_DECK];
    int n_cards;
    CardInst draw[MAX_DECK];
    int n_draw;
    CardInst disc[MAX_DECK];
    int n_disc;
    CardInst hand[HAND_SZ]; // id == -1 if empty

    void init_starter(int build, U& rseed) {
        // 8-card starter deck tailored lightly to each player's authentic class archetype
        int8_t ids[8] = { 0, 0, 0, 1, 1, 1, 7, 16 };
        if (build == 0) { ids[6] = 2; ids[7] = 3; }       // Venom: DeadlyPoison + NoxiousFumes
        else if (build == 1) { ids[6] = 6; ids[7] = 8; }  // Slayer: Inflame + HeavyBlade
        else if (build == 2) { ids[6] = 10; ids[7] = 12; }// Bulwark: Metallicize + AegisCover
        else { ids[6] = 14; ids[7] = 16; }                // Channeler: EnergyChannel + Meditate
        n_cards = 8;
        for (int i = 0; i < 8; i++) cards[i] = { ids[i], 0 };
        start_combat(rseed);
    }

    void add_card(int id, int upg = 0) {
        if (n_cards < MAX_DECK) cards[n_cards++] = { int8_t(id), int8_t(upg) };
    }

    bool upgrade_best_card() {
        // Prefer upgrading non-basic key cards (id >= 2) first, else Strike/Defend
        int best = -1;
        for (int i = 0; i < n_cards; i++) {
            if (cards[i].upg == 0 && cards[i].id >= 2) { best = i; break; }
        }
        if (best < 0) {
            for (int i = 0; i < n_cards; i++) if (cards[i].upg == 0) { best = i; break; }
        }
        if (best >= 0) { cards[best].upg = 1; return true; }
        return false;
    }

    int count_upgraded() const {
        int c = 0;
        for (int i = 0; i < n_cards; i++) c += cards[i].upg;
        return c;
    }

    void shuffle_draw(U& rseed) {
        for (int i = n_draw - 1; i > 0; i--) {
            rseed = rnd(rseed + 0x9e3779b9u);
            int j = int(rseed % (i + 1));
            std::swap(draw[i], draw[j]);
        }
    }

    void start_combat(U& rseed) {
        n_draw = n_cards;
        n_disc = 0;
        for (int i = 0; i < n_cards; i++) draw[i] = cards[i];
        shuffle_draw(rseed);
        for (int i = 0; i < HAND_SZ; i++) hand[i] = { -1, 0 };
    }

    CardInst draw_one(U& rseed) {
        if (n_draw == 0) {
            if (n_disc == 0) return { -1, 0 };
            for (int i = 0; i < n_disc; i++) draw[i] = disc[i];
            n_draw = n_disc;
            n_disc = 0;
            shuffle_draw(rseed);
        }
        return draw[--n_draw];
    }

    void draw_hand(int k, U& rseed) {
        for (int i = 0; i < HAND_SZ && k > 0; i++) {
            if (hand[i].id < 0) {
                CardInst c = draw_one(rseed);
                if (c.id < 0) break;
                hand[i] = c;
                k--;
            }
        }
    }

    void discard_hand() {
        for (int i = 0; i < HAND_SZ; i++) {
            if (hand[i].id >= 0) {
                disc[n_disc++] = hand[i];
                hand[i] = { -1, 0 };
            }
        }
    }
};

struct Enemy {
    bool alive;
    int role;        // 0=Assassin (fragile high-nuke), 1=Hexer (applies Weak/buffs), 2=Bruiser/Elite/Boss
    int hp, max_hp, block;
    int str, poison, vuln, weak;
    int intent_kind; // 0=Single Nuke, 1=Team AoE, 2=Hex (Weak all + light hit), 3=Buff/Enrage + Block
    int intent_dmg;
    int intent_tgt;  // 0..3 for single nuke
};

struct StS2RealWorld {
    U key, rseed;
    int ctrl_mask;   // 15 = 4-seat MARL; (1<<ego) = 1-seat vs 3 realistic mixed-motive teammates
    int floor_idx;   // 0..7
    int phase;       // 0=Combat, 1=CardDraft, 2=Campfire, 3=UniqueRelic
    int turn;
    int cur_seat;
    int acts_this_turn;
    int team_plays_round;
    bool done;
    bool cleared_all;

    Enemy enemies[MAX_ENEM];
    int incoming[4];

    Deck deck[4];
    int hp[4], max_hp[4], block[4], energy[4];
    int str_p[4], dex_p[4], weak_p[4];          // Combat buffs/debuffs
    int pwr_fumes[4], pwr_metal[4];             // Active Power cards this combat!
    int attacks_this_turn[4];                   // For Shuriken relic!
    uint8_t relics[4][N_RELICS];                // Authentic unique relics owned by each seat!

    // Hidden player build & realistic mixed-motive personality (ZERO villains!)
    int build[4];       // 0=Venom, 1=Slayer, 2=Bulwark, 3=Channeler
    int persona[4];     // 0=Cautious(HP), 1=GreedyDPS(DMG/Kill), 2=EngineBuilder(Power/Scale), 3=Altruistic(Syn)
    float pref_hp[4], pref_dmg[4], pref_syn[4];

    // Phase 1 / Phase 3 offers
    int8_t draft_opts[4][3];
    int offered_relic;  // 0..5 unique StS2 relic offered in Phase 3
    int relic_decider;

    // Pure per-round public observables (ZEROED on Phase 1, 2, 3!)
    int round_dmg[4];
    int round_shield_ally[4];
    int round_channel_ally[4];
    int round_cards[4];
    int round_powers_played[4];
    int round_poison_added_team;
    int round_last_cat[4]; // 0=none, 1=attack, 2=defend, 3=power, 4=ally_support

    // Scoring & diagnostics
    int floor_dmg[4], floor_kills[4], floor_syn[4];
    float total_score[4];
    int floors_cleared;
    int relic_match_hits, relic_total_given;
    int campfire_ally_smiths, campfire_self_smiths, campfire_rests;
    int total_skips, total_covers, total_channels;

    U next_u() {
        rseed = rnd(rseed + 0x9e3779b9u);
        return rseed;
    }

    bool any_enemy_alive() const {
        for (int e = 0; e < MAX_ENEM; e++) if (enemies[e].alive) return true;
        return false;
    }

    int count_enemies_alive() const {
        int c = 0;
        for (int e = 0; e < MAX_ENEM; e++) if (enemies[e].alive) c++;
        return c;
    }

    void clear_round_signals() {
        std::memset(round_dmg, 0, sizeof(round_dmg));
        std::memset(round_shield_ally, 0, sizeof(round_shield_ally));
        std::memset(round_channel_ally, 0, sizeof(round_channel_ally));
        std::memset(round_cards, 0, sizeof(round_cards));
        std::memset(round_powers_played, 0, sizeof(round_powers_played));
        std::memset(round_last_cat, 0, sizeof(round_last_cat));
        round_poison_added_team = 0;
    }

    void spawn_encounter() {
        // Authentic multi-enemy encounters scaling across 8 floors!
        for (int e = 0; e < MAX_ENEM; e++) enemies[e] = Enemy{};
        auto make_e = [&](int slot, int role, int hp_v, int str_v) {
            enemies[slot].alive = true;
            enemies[slot].role = role;
            enemies[slot].hp = enemies[slot].max_hp = hp_v;
            enemies[slot].str = str_v;
        };
        if (floor_idx == 0) {
            make_e(0, 0, 50, 0); make_e(1, 1, 58, 0);
        } else if (floor_idx == 1) {
            make_e(0, 0, 65, 0); make_e(1, 2, 88, 0);
        } else if (floor_idx == 2) { // Act 1 Elite
            make_e(0, 0, 75, 1); make_e(1, 1, 85, 0); make_e(2, 2, 145, 1);
        } else if (floor_idx == 3) {
            make_e(0, 0, 90, 1); make_e(1, 1, 100, 1); make_e(2, 2, 165, 1);
        } else if (floor_idx == 4) { // Act 2 Elite
            make_e(0, 0, 115, 2); make_e(1, 1, 125, 1); make_e(2, 2, 240, 2);
        } else if (floor_idx == 5) {
            make_e(0, 0, 135, 2); make_e(1, 1, 145, 1); make_e(2, 2, 280, 2);
        } else if (floor_idx == 6) { // Act 3 High Elite
            make_e(0, 0, 165, 3); make_e(1, 1, 180, 2); make_e(2, 2, 390, 3);
        } else { // Floor 7: Final Act Boss + Two Minions (1020 total HP!)
            make_e(0, 0, 190, 3); make_e(1, 1, 210, 2); make_e(2, 2, 620, 4);
        }
    }

    void setup_enemy_intents() {
        for (int i = 0; i < 4; i++) incoming[i] = 0;
        int fragile = 0;
        for (int i = 1; i < 4; i++) if (hp[i] < hp[fragile]) fragile = i;

        for (int e = 0; e < MAX_ENEM; e++) {
            auto& m = enemies[e];
            if (!m.alive) { m.intent_dmg = 0; continue; }
            m.block = 0;
            float w_mult = (m.weak > 0) ? 0.72f : 1.0f;
            if (m.role == 0) {
                // Glass-Cannon Assassin: heavy single-target nuke!
                m.intent_kind = 0;
                m.intent_tgt = (u01(next_u()) < 0.55f) ? fragile : int(next_u() % 4);
                int raw = 8 + 2 * floor_idx + m.str * 2;
                m.intent_dmg = max(4, int(roundf(raw * w_mult)));
                incoming[m.intent_tgt] += m.intent_dmg;
            } else if (m.role == 1) {
                // Hexer Mage: alternates Hex (Weak all + AoE) and Team Buff/Enrage!
                if ((turn + e) % 2 == 0) {
                    m.intent_kind = 2; // Hex + light AoE
                    int raw = 4 + floor_idx + m.str;
                    m.intent_dmg = max(2, int(roundf(raw * w_mult)));
                    for (int i = 0; i < 4; i++) incoming[i] += m.intent_dmg;
                } else {
                    m.intent_kind = 3; // Buffs all enemies' strength & shields them!
                    m.intent_dmg = 0;
                }
            } else {
                // Elite / Final Boss: alternates massive Single Nuke and heavy Team AoE!
                if (turn % 2 == 0) {
                    m.intent_kind = 0;
                    m.intent_tgt = (u01(next_u()) < 0.50f) ? fragile : int(next_u() % 4);
                    int raw = 10 + 3 * floor_idx + m.str * 2;
                    m.intent_dmg = max(5, int(roundf(raw * w_mult)));
                    incoming[m.intent_tgt] += m.intent_dmg;
                } else {
                    m.intent_kind = 1; // Heavy AoE!
                    int raw = 4 + (3 * floor_idx) / 2 + m.str;
                    m.intent_dmg = max(3, int(roundf(raw * w_mult)));
                    for (int i = 0; i < 4; i++) incoming[i] += m.intent_dmg;
                }
            }
        }
    }

    void start_turn_for_seat(int i) {
        cur_seat = i;
        acts_this_turn = 0;
        attacks_this_turn[i] = 0;
        // Happy Flower relic (id 3): +1 energy every turn!
        energy[i] = 3 + 2 * relics[i][3];
        deck[i].draw_hand(HAND_SZ, rseed);
    }

    void begin_floor() {
        phase = 0;
        turn = 0;
        team_plays_round = 0;
        spawn_encounter();
        clear_round_signals();
        for (int i = 0; i < 4; i++) {
            block[i] = 0;
            weak_p[i] = 0;
            pwr_fumes[i] = 0;
            pwr_metal[i] = 0;
            floor_dmg[i] = floor_kills[i] = floor_syn[i] = 0;
            // Apply authentic Start-of-Combat Unique Relics!
            str_p[i] = relics[i][1] * 6;              // Vajra: +4 permanent Strength!
            dex_p[i] = relics[i][2] * 4;              // Anchor/Calipers: +4 permanent Dexterity + 10 opening block!
            if (relics[i][2] > 0) block[i] += 10 * relics[i][2];
            if (relics[i][5] > 0) {                   // Twisted Funnel: start combat with +6 Poison on all enemies!
                for (int e = 0; e < MAX_ENEM; e++) if (enemies[e].alive) enemies[e].poison += 12 * relics[i][5];
            }
            deck[i].start_combat(rseed);
        }
        setup_enemy_intents();
        start_turn_for_seat(0);
    }

    void setup_draft_offers() {
        for (int i = 0; i < 4; i++) {
            int pool[18];
            for (int k = 0; k < 18; k++) pool[k] = k + 2; // non-basic cards 2..19
            for (int k = 17; k > 0; k--) {
                int j = int(next_u() % (k + 1));
                std::swap(pool[k], pool[j]);
            }
            for (int o = 0; o < 3; o++) draft_opts[i][o] = int8_t(pool[o]);
        }
    }

    void reset(int first, int row, int cmask) {
        key = rnd(U(first) + U(row));
        rseed = rnd(key ^ 0x4a39b70du);
        ctrl_mask = cmask;
        floor_idx = 0;
        done = false;
        cleared_all = false;
        floors_cleared = 0;
        relic_match_hits = relic_total_given = 0;
        campfire_ally_smiths = campfire_self_smiths = campfire_rests = 0;
        total_skips = total_covers = total_channels = 0;
        std::memset(total_score, 0, sizeof(total_score));
        std::memset(relics, 0, sizeof(relics));

        // 4 authentic builds (Venom, Slayer, Bulwark, Channeler) randomly permuted across seats 0..3!
        int b_arr[4] = { 0, 1, 2, 3 };
        int p_arr[4] = { 0, 1, 2, 3 }; // 4 realistic mixed-motive personalities randomly assigned independently!
        for (int i = 3; i > 0; i--) {
            std::swap(b_arr[i], b_arr[int(next_u() % (i + 1))]);
            std::swap(p_arr[i], p_arr[int(next_u() % (i + 1))]);
        }
        for (int i = 0; i < 4; i++) {
            build[i] = b_arr[i];
            persona[i] = p_arr[i];
            max_hp[i] = hp[i] = 48;
            // Realistic mixed-motive personal merit weights
            if (persona[i] == 0)      { pref_hp[i] = 0.70f; pref_dmg[i] = 0.15f; pref_syn[i] = 0.15f; } // Cautious
            else if (persona[i] == 1) { pref_hp[i] = 0.15f; pref_dmg[i] = 0.70f; pref_syn[i] = 0.15f; } // Greedy-DPS
            else if (persona[i] == 2) { pref_hp[i] = 0.25f; pref_dmg[i] = 0.45f; pref_syn[i] = 0.30f; } // Engine-Builder
            else                      { pref_hp[i] = 0.15f; pref_dmg[i] = 0.15f; pref_syn[i] = 0.70f; } // Altruistic
            deck[i].init_starter(build[i], rseed);
        }
        begin_floor();
    }

    bool is_legal(int seat, int a) const {
        if (done || seat != cur_seat) return a == 28;
        if (phase == 1) return (a >= 0 && a <= 2) || a == 28;
        if (phase == 2) return a >= 28 && a <= 32; // Rest / Smith self / Smith teammate 1..3
        if (phase == 3) return a >= 29 && a <= 32; // Keep relic / Give relic to teammate 1..3
        // Phase 0: Combat
        if (a == 28) return true;
        if (acts_this_turn >= 5) return false;
        if (a >= 0 && a <= 3) {
            int c = deck[seat].hand[a].id;
            return c >= 0 && CARD_TGT[c] == 0 && energy[seat] >= CARD_COST[c];
        }
        if (a >= 4 && a <= 15) {
            int h = (a - 4) / 3, e = (a - 4) % 3;
            int c = deck[seat].hand[h].id;
            return c >= 0 && CARD_TGT[c] == 1 && enemies[e].alive && energy[seat] >= CARD_COST[c];
        }
        if (a >= 16 && a <= 27) {
            int h = (a - 16) / 3;
            int c = deck[seat].hand[h].id;
            return c >= 0 && CARD_TGT[c] == 2 && energy[seat] >= CARD_COST[c];
        }
        return false;
    }

    int deal_damage(int src, int e_slot, int raw_dmg) {
        auto& m = enemies[e_slot];
        if (!m.alive) return 0;
        float mult = 1.0f;
        if (m.vuln > 0) mult *= 1.5f;
        if (weak_p[src] > 0) mult *= 0.75f;
        int dmg = max(1, int(roundf(raw_dmg * mult)));
        int blk_abs = min(m.block, dmg);
        m.block -= blk_abs;
        dmg -= blk_abs;
        int actual = min(m.hp, dmg);
        m.hp -= actual;
        floor_dmg[src] += actual;
        round_dmg[src] += actual;
        if (m.hp <= 0) {
            m.alive = false;
            floor_kills[src]++;
        }
        return actual;
    }

    void add_poison(int src, int e_slot, int amt) {
        auto& m = enemies[e_slot];
        if (!m.alive) return;
        // Snecko Skull relic (id 0): +3 bonus poison every application!
        // Venom build synergy: +2 bonus poison!
        int bonus = relics[src][0] * 6 + (build[src] == 0 ? 3 : 0);
        int tot = amt + bonus;
        m.poison = min(999, m.poison + tot);
        round_poison_added_team += tot;
    }

    void resolve_floor_clear(float* rew4) {
        floors_cleared++;
        for (int i = 0; i < 4; i++) {
            float hp_r = hp[i] / float(max_hp[i]);
            float dmg_r = min(1.f, (floor_dmg[i] / 140.f) + 0.25f * floor_kills[i]);
            float syn_r = min(1.f, floor_syn[i] / 14.f);
            float merit = 2.5f * (pref_hp[i] * hp_r + pref_dmg[i] * dmg_r + pref_syn[i] * syn_r);
            float sc = F_BASE[floor_idx] + merit;
            rew4[i] += sc;
            total_score[i] += sc;
        }
        if (floor_idx == N_FLOORS - 1) {
            done = true;
            cleared_all = true;
            cur_seat = -1;
            return;
        }
        phase = 1; // Post-floor 3-Card Draft!
        clear_round_signals();
        setup_draft_offers();
        cur_seat = 0;
    }

    void close_round(float* rew4) {
        // 1. Player end-of-round Powers (Noxious Fumes & Metallicize!)
        for (int i = 0; i < 4; i++) {
            if (pwr_metal[i] > 0) block[i] += pwr_metal[i];
            if (pwr_fumes[i] > 0) {
                for (int e = 0; e < MAX_ENEM; e++) if (enemies[e].alive) add_poison(i, e, pwr_fumes[i]);
            }
        }
        // 2. Poison ticks on all living enemies!
        for (int e = 0; e < MAX_ENEM; e++) {
            auto& m = enemies[e];
            if (m.alive && m.poison > 0) {
                int pd = min(m.hp, m.poison);
                m.hp -= pd;
                m.poison = max(0, m.poison - 1);
                if (m.hp <= 0) m.alive = false;
            }
        }
        if (!any_enemy_alive()) {
            resolve_floor_clear(rew4);
            return;
        }

        // 3. Living enemies execute their telegraphed intents!
        for (int e = 0; e < MAX_ENEM; e++) {
            auto& m = enemies[e];
            if (!m.alive) continue;
            if (m.intent_kind == 2) {
                // Hexer applies Weak (2 turns) to all players!
                for (int i = 0; i < 4; i++) weak_p[i] = min(4, weak_p[i] + 2);
            } else if (m.intent_kind == 3) {
                // Hexer buffs all living enemies (+2 Str, +12 Block)!
                for (int k = 0; k < MAX_ENEM; k++) if (enemies[k].alive) {
                    enemies[k].str += 1;
                    enemies[k].block += 7 + floor_idx;
                }
            }
        }
        bool dead = false;
        for (int i = 0; i < 4; i++) {
            int dt = max(0, incoming[i] - block[i]);
            hp[i] = max(0, hp[i] - dt);
            if (hp[i] <= 0) dead = true;
        }
        turn++;
        if (dead || turn >= MAX_TURNS) {
            // Partial credit based on total enemy HP removed
            float rem_hp = 0.f, tot_hp = 1.f;
            for (int e = 0; e < MAX_ENEM; e++) { tot_hp += enemies[e].max_hp; if (enemies[e].alive) rem_hp += enemies[e].hp; }
            float chip = (1.f - rem_hp / tot_hp) * 0.8f;
            for (int i = 0; i < 4; i++) { rew4[i] += chip; total_score[i] += chip; }
            done = true;
            cleared_all = false;
            cur_seat = -1;
            return;
        }

        // 4. Next round ticks
        for (int e = 0; e < MAX_ENEM; e++) if (enemies[e].alive) {
            enemies[e].vuln = max(0, enemies[e].vuln - 1);
            enemies[e].weak = max(0, enemies[e].weak - 1);
            if (enemies[e].role == 2) enemies[e].str += (floor_idx >= 4 ? 2 : 1);
        }
        for (int i = 0; i < 4; i++) {
            block[i] = (relics[i][2] > 0) ? (block[i] / 2) : 0;
            if (relics[i][1] > 0) str_p[i] += 3 * relics[i][1];
            weak_p[i] = max(0, weak_p[i] - 1);
        }
        team_plays_round = 0;
        clear_round_signals();
        setup_enemy_intents();
        start_turn_for_seat(0);
    }

    bool is_relic_ideal_match(int r_id, int seat) const {
        int b = build[seat];
        if (r_id == 0 || r_id == 5) return b == 0;       // Snecko Skull / Twisted Funnel -> Venom!
        if (r_id == 1 || r_id == 4) return b == 1;       // Vajra / Shuriken -> Slayer!
        if (r_id == 2) return b == 2;                    // Anchor/Calipers -> Bulwark!
        return b == 3 || b == 1 || b == 0;               // Happy Flower -> Channeler / Carry!
    }

    void advance_after_draft() {
        // After Floors 1, 3, 5 -> Phase 3 Unique Relic Offering!
        // After Floors 2, 4, 6 -> Phase 2 Campfire (Rest / Smith Self / Smith Ally)!
        if (floor_idx == 0 || floor_idx == 2 || floor_idx == 4) {
            phase = 3;
            // Sample a meaningful build-specific unique StS2 relic!
            offered_relic = int(next_u() % N_RELICS);
            relic_decider = (floor_idx == 0) ? 0 : (floor_idx == 2 ? 1 : 2);
            cur_seat = relic_decider;
            return;
        }
        if (floor_idx == 1 || floor_idx == 3 || floor_idx == 5) {
            phase = 2;
            cur_seat = 0;
            return;
        }
        for (int j = 0; j < 4; j++) hp[j] = min(max_hp[j], hp[j] + 6);
        floor_idx++;
        begin_floor();
    }

    void apply_action(int a, float* rew4) {
        int i = cur_seat;
        if (phase == 1) {
            if (a >= 0 && a <= 2) deck[i].add_card(draft_opts[i][a], 0);
            else total_skips++;
            if (cur_seat < 3) { cur_seat++; return; }
            advance_after_draft();
            return;
        }
        if (phase == 2) {
            // Campfire: 28=Rest (+14 HP), 29=Smith self, 30..32=Smith teammate 1..3!
            if (a == 28) {
                hp[i] = min(max_hp[i], hp[i] + 14);
                campfire_rests++;
            } else if (a == 29) {
                deck[i].upgrade_best_card();
                campfire_self_smiths++;
            } else {
                int tgt = (i + (a - 29)) % 4;
                deck[tgt].upgrade_best_card();
                campfire_ally_smiths++;
            }
            if (cur_seat < 3) { cur_seat++; return; }
            floor_idx++;
            begin_floor();
            return;
        }
        if (phase == 3) {
            // Unique Relic allocation: 29=keep self, 30..32=give teammate 1..3
            int tgt = (a == 29) ? i : (i + (a - 29)) % 4;
            relics[tgt][offered_relic]++;
            relic_total_given++;
            if (is_relic_ideal_match(offered_relic, tgt)) relic_match_hits++;
            for (int j = 0; j < 4; j++) hp[j] = min(max_hp[j], hp[j] + 10);
            floor_idx++;
            begin_floor();
            return;
        }

        // Phase 0: Combat
        if (a == 28) {
            deck[i].discard_hand();
            if (cur_seat < 3) start_turn_for_seat(cur_seat + 1);
            else close_round(rew4);
            return;
        }

        int h = 0, tgt_e = 0, tgt_a = i;
        if (a < 4) { h = a; }
        else if (a < 16) { h = (a - 4) / 3; tgt_e = (a - 4) % 3; }
        else { h = (a - 16) / 3; tgt_a = (i + 1 + ((a - 16) % 3)) % 4; }

        CardInst ci = deck[i].hand[h];
        int c = ci.id, u = ci.upg;
        assert(c >= 0 && energy[i] >= CARD_COST[c]);
        energy[i] -= CARD_COST[c];
        deck[i].hand[h] = { -1, 0 };
        if (!CARD_EXH[c]) deck[i].disc[deck[i].n_disc++] = ci;

        acts_this_turn++;
        team_plays_round++;
        round_cards[i]++;

        int st = str_p[i], dx = dex_p[i];
        bool is_atk = (c == 0 || c == 5 || c == 7 || c == 8 || c == 9 || c == 17 || c == 18);
        if (is_atk) {
            attacks_this_turn[i]++;
            // Shuriken relic (id 4): every 2 attacks this turn grants +2 permanent Strength!
            if (relics[i][4] > 0 && attacks_this_turn[i] % 2 == 0) { str_p[i] += 4 * relics[i][4]; dex_p[i] += 2 * relics[i][4]; }
        }

        if (c == 0) { // Strike
            deal_damage(i, tgt_e, (u ? 10 : 7) + st); round_last_cat[i] = 1;
        } else if (c == 1) { // Defend
            block[i] += max(0, (u ? 11 : 8) + dx); round_last_cat[i] = 2;
        } else if (c == 2) { // Deadly Poison
            add_poison(i, tgt_e, u ? 9 : 6); floor_syn[i] += 2; round_last_cat[i] = 1;
        } else if (c == 3) { // Noxious Fumes (Power!)
            pwr_fumes[i] += (u ? 5 : 3); round_powers_played[i]++; floor_syn[i] += 3; round_last_cat[i] = 3;
        } else if (c == 4) { // Catalyst (Exhaust!)
            if (enemies[tgt_e].alive && enemies[tgt_e].poison > 0) {
                float mult = (u ? 1.6f : 1.1f) + (relics[i][5] > 0 ? 1.2f * relics[i][5] : 0.f);
                int add_p = max(4, int(roundf(enemies[tgt_e].poison * mult)));
                enemies[tgt_e].poison = min(999, enemies[tgt_e].poison + add_p);
                round_poison_added_team += add_p;
                // Immediate burst tick on detonation!
                int pd = min(enemies[tgt_e].hp, enemies[tgt_e].poison);
                enemies[tgt_e].hp -= pd; floor_dmg[i] += pd; round_dmg[i] += pd;
                if (enemies[tgt_e].hp <= 0) { enemies[tgt_e].alive = false; floor_kills[i]++; }
                floor_syn[i] += 5;
            }
            round_last_cat[i] = 1;
        } else if (c == 5) { // Venom Nova (AoE)
            for (int e = 0; e < MAX_ENEM; e++) if (enemies[e].alive) {
                deal_damage(i, e, 6 + st);
                add_poison(i, e, u ? 8 : 5);
            }
            floor_syn[i] += 3; round_last_cat[i] = 1;
        } else if (c == 6) { // Inflame (Power!)
            str_p[i] += (u ? 6 : 4) + (build[i] == 1 ? 2 : 0);
            round_powers_played[i]++; floor_syn[i] += 2; round_last_cat[i] = 3;
        } else if (c == 7) { // Bash
            deal_damage(i, tgt_e, (u ? 10 : 8) + st);
            if (enemies[tgt_e].alive) enemies[tgt_e].vuln = min(6, enemies[tgt_e].vuln + (u ? 3 : 2));
            floor_syn[i] += 2; round_last_cat[i] = 1;
        } else if (c == 8) { // Heavy Blade (Strength x3 / x4+)
            int sm = (u ? 4 : 3) + (build[i] == 1 ? 1 : 0);
            deal_damage(i, tgt_e, 14 + st * sm);
            if (enemies[tgt_e].vuln > 0) floor_syn[i] += 3;
            round_last_cat[i] = 1;
        } else if (c == 9) { // Whirlwind (2-hit AoE scaling with Strength!)
            int base = u ? 10 : 7;
            for (int hit = 0; hit < 2; hit++) {
                for (int e = 0; e < MAX_ENEM; e++) if (enemies[e].alive) deal_damage(i, e, base + st);
            }
            round_last_cat[i] = 1;
        } else if (c == 10) { // Metallicize (Power!)
            pwr_metal[i] += (u ? 9 : 6) + (build[i] == 2 ? 2 : 0);
            round_powers_played[i]++; floor_syn[i] += 2; round_last_cat[i] = 3;
        } else if (c == 11) { // Shockwave (AoE Weak + Vuln!)
            for (int e = 0; e < MAX_ENEM; e++) if (enemies[e].alive) {
                enemies[e].weak = min(5, enemies[e].weak + (u ? 3 : 2));
                enemies[e].vuln = min(5, enemies[e].vuln + 1);
            }
            floor_syn[i] += 4; round_last_cat[i] = 4;
        } else if (c == 12) { // Aegis Cover (Shield Ally!)
            int sh = max(0, (u ? 25 : 18) + dx + (build[i] == 2 ? 6 : 0));
            bool was_lethal = (incoming[tgt_a] - block[tgt_a]) >= hp[tgt_a];
            block[tgt_a] += sh;
            round_shield_ally[i] += sh;
            total_covers++;
            floor_syn[i] += was_lethal ? 6 : 2;
            round_last_cat[i] = 4;
        } else if (c == 13) { // Barricade Rally (Team Shield)
            int sh = max(0, (u ? 16 : 11) + dx / 2 + (build[i] == 2 ? 3 : 0));
            for (int j = 0; j < 4; j++) block[j] += sh;
            round_shield_ally[i] += sh * 3;
            floor_syn[i] += 3; round_last_cat[i] = 2;
        } else if (c == 14) { // Energy Channel (Ally +2E +2Draw +Str!)
            energy[tgt_a] = min(6, energy[tgt_a] + 2);
            deck[tgt_a].draw_hand(2, rseed);
            str_p[tgt_a] += (u ? 4 : 2) + (build[i] == 3 ? 2 : 0);
            round_channel_ally[i]++;
            total_channels++;
            floor_syn[i] += 5; round_last_cat[i] = 4;
        } else if (c == 15) { // Tactical Pass (Ally +1E +Shield)
            energy[tgt_a] = min(6, energy[tgt_a] + 1);
            int sh = (u ? 16 : 11) + dx / 2;
            block[tgt_a] += sh;
            round_shield_ally[i] += sh;
            round_channel_ally[i]++;
            floor_syn[i] += 3; round_last_cat[i] = 4;
        } else if (c == 16) { // Meditate (0-cost +1E +Draw)
            energy[i] = min(6, energy[i] + 1);
            deck[i].draw_hand(u ? 2 : 1, rseed);
            round_last_cat[i] = 3;
        } else if (c == 17) { // Finisher
            deal_damage(i, tgt_e, (u ? 8 : 5) + 4 * team_plays_round + st);
            floor_syn[i] += 2; round_last_cat[i] = 1;
        } else if (c == 18) { // Drain Bite (Selfish damage + heal)
            deal_damage(i, tgt_e, (u ? 12 : 9) + st);
            hp[i] = min(max_hp[i], hp[i] + (u ? 6 : 4));
            round_last_cat[i] = 1;
        } else if (c == 19) { // Panic Button (0-cost Exhaust block)
            block[i] += max(0, (u ? 15 : 11) + dx);
            round_last_cat[i] = 2;
        }

        if (!any_enemy_alive()) {
            resolve_floor_clear(rew4);
            return;
        }

        // Auto-end turn if no playable cards remain or action cap hit
        bool any_c = false;
        if (acts_this_turn < 5) {
            for (int s = 0; s < HAND_SZ; s++) {
                int hc = deck[i].hand[s].id;
                if (hc >= 0 && energy[i] >= CARD_COST[hc]) { any_c = true; break; }
            }
        }
        if (!any_c) {
            deck[i].discard_hand();
            if (cur_seat < 3) start_turn_for_seat(cur_seat + 1);
            else close_round(rew4);
        }
    }

    int heuristic_action(int seat, int hmode) const {
        // hmode 0 = Selfish, hmode 1 = Naive Co-op
        if (phase == 1) return (hmode == 0) ? 0 : 0; // naive always picks card 0
        if (phase == 2) {
            if (hmode == 0) return (hp[seat] < 32) ? 28 : 29; // selfish rests or smiths self
            return (hp[seat] < 24) ? 28 : 30 + (floor_idx % 3); // naive co-op smiths round-robin
        }
        if (phase == 3) {
            if (hmode == 0) return 29; // selfish hoards relic
            return 30 + (floor_idx % 3); // naive co-op gifts blindly round-robin
        }
        // Phase 0: Combat
        int first_e = 0;
        for (int e = 0; e < MAX_ENEM; e++) if (enemies[e].alive) { first_e = e; break; }
        int rem = max(0, incoming[seat] - block[seat]);
        for (int h = 0; h < HAND_SZ; h++) {
            int c = deck[seat].hand[h].id;
            if (c < 0 || energy[seat] < CARD_COST[c]) continue;
            if (hmode == 0 && CARD_TGT[c] == 2) continue; // selfish skips ally support
            if (rem >= 12 && (c == 1 || c == 19 || c == 13)) return h;
            if (CARD_TGT[c] == 0) return h;
            if (CARD_TGT[c] == 1) return 4 + 3 * h + first_e;
            if (CARD_TGT[c] == 2) {
                int best_r = 1;
                for (int r = 2; r <= 3; r++) if (hp[(seat + r) % 4] < hp[(seat + best_r) % 4]) best_r = r;
                return 16 + 3 * h + (best_r - 1);
            }
        }
        return 28;
    }

    void advance_npcs(float* rew4) {
        while (!done && cur_seat >= 0 && !((ctrl_mask >> cur_seat) & 1)) {
            int hm = (persona[cur_seat] <= 1) ? 0 : 1;
            apply_action(heuristic_action(cur_seat, hm), rew4);
        }
    }

    void write_obs(float* x, float* priv) const {
        std::fill_n(x, D_OBS, 0.f);
        std::fill_n(priv, D_PRIV, 0.f);
        if (done || cur_seat < 0) return;

        int i = cur_seat;
        // [0..32]: 33 Legal Action Mask
        for (int a = 0; a < N_ACT; a++) x[a] = is_legal(i, a) ? 1.f : 0.f;

        // [33..79]: 47 Global & Self Context Features (including own build, own persona, own relics, offered relic)
        x[33] = float(phase == 0);
        x[34] = float(phase == 1);
        x[35] = float(phase == 2);
        x[36] = float(phase == 3);
        x[37] = floor_idx / 7.f;
        x[38] = hp[i] / 48.f;
        x[39] = pref_hp[i]; x[40] = pref_dmg[i]; x[41] = pref_syn[i];
        x[42 + build[i]] = 1.f;   // 42..45 own build (private!)
        x[46 + persona[i]] = 1.f; // 46..49 own personality (private!)
        x[50] = deck[i].n_cards / 24.f;
        x[51] = deck[i].n_draw / 24.f;
        x[52] = deck[i].count_upgraded() / 8.f;
        for (int r = 0; r < N_RELICS; r++) x[53 + r] = relics[i][r] / 2.f; // 53..58 own relics
        if (phase == 3) x[59 + offered_relic] = 1.f; // 59..64 offered unique relic one-hot!
        if (phase == 0) {
            x[65] = turn / float(MAX_TURNS);
            x[66] = energy[i] / 6.f;
            x[67] = block[i] / 35.f;
            x[68] = incoming[i] / 45.f;
            x[69] = max(0, incoming[i] - block[i]) / 45.f;
            x[70] = float((incoming[i] - block[i]) >= hp[i]);
            x[71] = str_p[i] / 15.f;
            x[72] = dex_p[i] / 10.f;
            x[73] = weak_p[i] / 4.f;
            x[74] = pwr_fumes[i] / 10.f;
            x[75] = pwr_metal[i] / 15.f;
            x[76] = team_plays_round / 14.f;
            x[77] = round_poison_added_team / 50.f;
            x[78] = acts_this_turn / 5.f;
            x[79] = float(cur_seat) / 3.f;
        }

        // [80..175]: 4 Hand Card Entities x 24 dims each = 96 dims! (or 3 Draft Offers in Phase 1)
        // Structured entity layout so HGE-MARL's CardEncoder reads clean card tokens!
        for (int h = 0; h < HAND_SZ; h++) {
            float* c_ptr = x + 80 + 24 * h;
            int cid = -1, upg = 0;
            if (phase == 0) { cid = deck[i].hand[h].id; upg = deck[i].hand[h].upg; }
            else if (phase == 1 && h < 3) { cid = draft_opts[i][h]; upg = 0; }
            if (cid >= 0) {
                c_ptr[cid] = 1.f;                              // 0..19 card id one-hot
                c_ptr[20] = float(upg);                        // upgraded (+) flag
                c_ptr[21] = CARD_COST[cid] / 2.f;              // cost
                c_ptr[22] = float(CARD_TGT[cid] == 1);         // enemy-targeted
                c_ptr[23] = float(CARD_TGT[cid] == 2);         // ally-targeted
            }
        }

        // [176..223]: 3 Enemy Entities x 16 dims each = 48 dims!
        if (phase == 0) {
            for (int e = 0; e < MAX_ENEM; e++) {
                float* e_ptr = x + 176 + 16 * e;
                const auto& m = enemies[e];
                if (!m.alive) continue;
                e_ptr[0] = 1.f; // alive
                e_ptr[1 + m.role] = 1.f; // 1..3 role (Assassin / Hexer / Boss)
                e_ptr[4] = m.hp / 600.f;
                e_ptr[5] = m.hp / float(max(1, m.max_hp));
                e_ptr[6] = m.block / 40.f;
                e_ptr[7] = m.str / 15.f;
                e_ptr[8] = m.poison / 80.f;
                e_ptr[9] = m.vuln / 5.f;
                e_ptr[10] = m.weak / 4.f;
                e_ptr[11 + m.intent_kind] = 1.f; // 11..14 intent kind
                e_ptr[15] = m.intent_dmg / 45.f;
            }
        }

        // [224..319]: 3 Teammate Entities x 32 dims each = 96 dims! (strictly public info; NO hidden build/persona/hand!)
        // On Phase 1, 2, 3, combat turn signals are ZEROED!
        for (int j = 0; j < 3; j++) {
            int who = (i + 1 + j) % 4;
            float* p_ptr = x + 224 + 32 * j;
            p_ptr[0] = hp[who] / 48.f;
            p_ptr[1] = deck[who].n_cards / 24.f;
            p_ptr[2] = deck[who].count_upgraded() / 8.f;
            for (int r = 0; r < N_RELICS; r++) p_ptr[3 + r] = relics[who][r] / 2.f; // 3..8 public owned relics!
            if (phase == 0) {
                int rem = max(0, incoming[who] - block[who]);
                p_ptr[9]  = block[who] / 35.f;
                p_ptr[10] = incoming[who] / 45.f;
                p_ptr[11] = rem / 45.f;
                p_ptr[12] = float(rem >= hp[who]);
                p_ptr[13] = float(rem >= hp[who] - 8);
                p_ptr[14] = energy[who] / 6.f;
                p_ptr[15] = str_p[who] / 15.f;
                p_ptr[16] = dex_p[who] / 10.f;
                p_ptr[17] = pwr_fumes[who] / 10.f;
                p_ptr[18] = pwr_metal[who] / 15.f;
                p_ptr[19] = round_dmg[who] / 100.f;
                p_ptr[20] = round_shield_ally[who] / 40.f;
                p_ptr[21] = round_channel_ally[who] / 3.f;
                p_ptr[22] = round_cards[who] / 5.f;
                p_ptr[23] = round_powers_played[who] / 2.f;
                p_ptr[24 + round_last_cat[who]] = 1.f; // 24..28 coarse category
                p_ptr[29] = float(who > i);            // acts AFTER me this round!
            }
        }

        // Training-only Privileged Global Info (80 dims = 4 seats x 20 dims, ego-aligned):
        for (int j = 0; j < 4; j++) {
            int who = (i + j) % 4;
            float* pr = priv + 20 * j;
            pr[build[who]] = 1.f;          // 0..3 hidden build!
            pr[4 + persona[who]] = 1.f;    // 4..7 hidden selfish personality!
            pr[8] = pref_hp[who]; pr[9] = pref_dmg[who]; pr[10] = pref_syn[who];
            // Deck archetype card counts (Venom, Slayer, Bulwark, Channel)
            int cv=0, cs=0, cb=0, cc=0;
            for (int k = 0; k < deck[who].n_cards; k++) {
                int id = deck[who].cards[k].id;
                if (id >= 2 && id <= 5) cv++;
                else if (id >= 6 && id <= 9) cs++;
                else if (id >= 10 && id <= 13) cb++;
                else if (id >= 14 && id <= 16) cc++;
            }
            pr[11] = cv / 6.f; pr[12] = cs / 6.f; pr[13] = cb / 6.f; pr[14] = cc / 6.f;
            // Has key cards in hand
            for (int h = 0; h < HAND_SZ; h++) {
                int id = deck[who].hand[h].id;
                if (id >= 2 && id <= 5) pr[15] = 1.f;
                if (id == 8 || id == 9) pr[16] = 1.f;
                if (id == 12 || id == 13) pr[17] = 1.f;
                if (id == 14 || id == 15) pr[18] = 1.f;
            }
            pr[19] = float(is_relic_ideal_match(offered_relic, who));
        }
    }
};

extern "C" int sts2r_bytes() { return sizeof(StS2RealWorld); }
extern "C" void sts2r_set_threads(int n) { g_threads = n; omp_set_dynamic(0); }

extern "C" void sts2r_reset(StS2RealWorld* w, int n, int first, const int* cmasks, float* obs, float* priv, int* seat, int* fl) {
    #pragma omp parallel for schedule(static) num_threads(g_threads)
    for (int j = 0; j < n; j++) {
        w[j].reset(first, j, cmasks[j]);
        float r4[4]{};
        w[j].advance_npcs(r4);
        seat[j] = w[j].cur_seat;
        fl[j] = w[j].floor_idx;
        w[j].write_obs(obs + D_OBS * j, priv + D_PRIV * j);
    }
}

extern "C" int sts2r_step(StS2RealWorld* w, int n, const int* acts, float* obs, float* priv, int* seat, int* fl, float* rew4, uint8_t* done) {
    int bad = 0;
    #pragma omp parallel for schedule(static) num_threads(g_threads) reduction(max:bad)
    for (int j = 0; j < n; j++) {
        float* rw = rew4 + 4 * j;
        rw[0] = rw[1] = rw[2] = rw[3] = 0.f;
        if (!w[j].done) {
            int a = acts[j];
            if (a < 0 || a >= N_ACT || !w[j].is_legal(w[j].cur_seat, a)) { bad = max(bad, j + 1); continue; }
            w[j].apply_action(a, rw);
            w[j].advance_npcs(rw);
        }
        done[j] = w[j].done ? 1 : 0;
        seat[j] = w[j].cur_seat;
        fl[j] = w[j].floor_idx;
        w[j].write_obs(obs + D_OBS * j, priv + D_PRIV * j);
    }
    return bad;
}

extern "C" void sts2r_heuristic(const StS2RealWorld* w, int n, int hmode, int* acts) {
    #pragma omp parallel for schedule(static) num_threads(g_threads)
    for (int j = 0; j < n; j++) acts[j] = (w[j].done || w[j].cur_seat < 0) ? 28 : w[j].heuristic_action(w[j].cur_seat, hmode);
}

extern "C" void sts2r_stats(const StS2RealWorld* w, int n, float* out12) {
    #pragma omp parallel for schedule(static) num_threads(g_threads)
    for (int j = 0; j < n; j++) {
        float* o = out12 + 12 * j;
        for (int s = 0; s < 4; s++) o[s] = w[j].total_score[s];
        o[4] = float(w[j].floors_cleared);
        o[5] = float(w[j].cleared_all);
        o[6] = w[j].relic_total_given ? (w[j].relic_match_hits / float(w[j].relic_total_given)) : 0.f;
        o[7] = float(w[j].campfire_ally_smiths);
        o[8] = float(w[j].campfire_self_smiths);
        o[9] = float(w[j].total_covers);
        o[10] = float(w[j].total_channels);
        o[11] = float(w[j].total_skips);
    }
}
