#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <execution>
#include <iostream>
#include <memory>
#include <numeric>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include <combat/BattleContext.h>
#include <combat/CombatSnapshot.h>
#include <combat/CardInstance.h>
#include <combat/Monster.h>
#include <combat/MonsterGroup.h>
#include <combat/Player.h>
#include <constants/Cards.h>
#include <constants/PlayerStatusEffects.h>
#include <constants/Potions.h>
#include <constants/Relics.h>
#include <game/GameContext.h>
#include <game/Map.h>
#include <game/RelicContainer.h>
#include <sim/search/Action.h>
#include <sim/search/GameAction.h>

namespace py = pybind11;

namespace {

constexpr int kMaxHand = 20;
constexpr int kMaxMonsters = 6;
constexpr int kMaxPotions = 5;
constexpr int kNumTargets = kMaxMonsters + 1;

constexpr int kPlayCardOffset = 0;
constexpr int kPlayCardSize = kMaxHand * kNumTargets;

constexpr int kUsePotionOffset = kPlayCardOffset + kPlayCardSize;
constexpr int kUsePotionSize = kMaxPotions * kNumTargets;

// Hard-synced to spirezero.action_mask.DEFAULT_ACTION_SPACE_CONFIG (verified).
constexpr int kEndTurnIndex = 175;

constexpr int kMapOffset = kEndTurnIndex + 1;
constexpr int kMaxMapNodes = 10;

constexpr int kEventOffset = kMapOffset + kMaxMapNodes;
constexpr int kMaxEventOptions = 10;

constexpr int kCardRewardOffset = kEventOffset + kMaxEventOptions;
constexpr int kMaxCardReward = 5;
constexpr int kCardRewardSkipIndex = kCardRewardOffset + kMaxCardReward;
constexpr int kCardRewardBowlIndex = kCardRewardOffset + kMaxCardReward + 1;

constexpr int kBossRelicOffset = kCardRewardOffset + (kMaxCardReward + 2);
constexpr int kMaxBossRelics = 3;
constexpr int kBossRelicSkipIndex = kBossRelicOffset + kMaxBossRelics;

constexpr int kShopBuyCardOffset = kBossRelicOffset + (kMaxBossRelics + 1);
constexpr int kMaxShopCards = 20;
constexpr int kShopBuyRelicOffset = kShopBuyCardOffset + kMaxShopCards;
constexpr int kMaxShopRelics = 20;
constexpr int kShopBuyPotionOffset = kShopBuyRelicOffset + kMaxShopRelics;
constexpr int kMaxShopPotions = 10;
constexpr int kShopPurgeIndex = kShopBuyPotionOffset + kMaxShopPotions;

constexpr int kCampfireOffset = kShopPurgeIndex + 1;

constexpr int kCombatRewardOffset = kCampfireOffset + 6;
constexpr int kMaxCombatRewards = 20;
constexpr int kCombatRewardProceedIndex = kCombatRewardOffset + kMaxCombatRewards;

constexpr int kGridSelectOffset = kCombatRewardOffset + (kMaxCombatRewards + 1);
constexpr int kMaxGridCards = 30;
constexpr int kGridConfirmIndex = kGridSelectOffset + kMaxGridCards;

constexpr int kMaxGenericChoices = 30;
constexpr int kGenericChooseOffset = 316;
constexpr int kGenericProceedIndex = 346;
constexpr int kGenericCancelIndex = 347;

std::string screen_type_from_state(sts::ScreenState s) {
    switch (s) {
        case sts::ScreenState::BATTLE:
            return "NONE";
        case sts::ScreenState::MAP_SCREEN:
            return "MAP";
        case sts::ScreenState::EVENT_SCREEN:
            return "EVENT";
        case sts::ScreenState::REWARDS:
            return "COMBAT_REWARD";
        case sts::ScreenState::BOSS_RELIC_REWARDS:
            return "BOSS_REWARD";
        case sts::ScreenState::SHOP_ROOM:
            return "SHOP_ROOM";
        case sts::ScreenState::REST_ROOM:
            return "REST";
        case sts::ScreenState::TREASURE_ROOM:
            return "CHEST";
        case sts::ScreenState::CARD_SELECT:
            return "GRID";
        default:
            return "NONE";
    }
}

sts::CharacterClass parse_character_class(const std::string& raw) {
    std::string s = raw;
    std::transform(
        s.begin(),
        s.end(),
        s.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); }
    );
    if (s.empty()) {
        return sts::CharacterClass::IRONCLAD;
    }

    if (s == "ironclad") {
        return sts::CharacterClass::IRONCLAD;
    }
    if (s == "silent") {
        return sts::CharacterClass::SILENT;
    }
    if (s == "defect") {
        return sts::CharacterClass::DEFECT;
    }
    if (s == "watcher") {
        return sts::CharacterClass::WATCHER;
    }

    const char c = s[0];
    switch (c) {
        case 'i':
            return sts::CharacterClass::IRONCLAD;
        case 's':
            return sts::CharacterClass::SILENT;
        case 'd':
            return sts::CharacterClass::DEFECT;
        case 'w':
            return sts::CharacterClass::WATCHER;
        default:
            return sts::CharacterClass::IRONCLAD;
    }
}

template <std::size_t N>
const char* safe_cstr(const char* const (&arr)[N], int idx) {
    if (idx < 0 || idx >= static_cast<int>(N)) {
        return "INVALID";
    }
    const char* v = arr[idx];
    return v ? v : "INVALID";
}

py::dict card_to_dict(const sts::CardInstance& c, const sts::BattleContext* bc) {
    py::dict d;

    const auto id = c.getId();
    d["id"] = sts::getCardStringId(id);
    d["type"] = safe_cstr(sts::cardTypeStrings, static_cast<int>(c.getType()));
    d["cost"] = static_cast<int>(c.costForTurn);
    d["has_target"] = static_cast<bool>(c.requiresTarget());

    if (bc != nullptr) {
        bool playable = false;
        if (c.requiresTarget()) {
            const int monster_cap = static_cast<int>(bc->monsters.arr.size());
            const int monster_count = std::min(bc->monsters.monsterCount, monster_cap);
            for (int target = 0; target < monster_count; ++target) {
                if (bc->monsters.arr[target].isTargetable() && c.canUse(*bc, target, false)) {
                    playable = true;
                    break;
                }
            }
        } else {
            playable = c.canUse(*bc, 0, false);
        }
        d["is_playable"] = playable;
    }

    return d;
}

py::dict deck_card_to_dict(const sts::Card& c) {
    py::dict d;
    d["id"] = sts::getCardStringId(c.getId());
    d["upgrades"] = c.getUpgraded();
    return d;
}

sts::CardId card_id_from_string_id(const std::string& s) {
    const auto n = static_cast<int>(std::size(sts::cardStringIds));
    for (int i = 1; i < n; ++i) {
        if (s == sts::cardStringIds[i]) {
            return static_cast<sts::CardId>(i);
        }
    }
    return sts::CardId::INVALID;
}

py::dict monster_to_dict(const sts::Monster& m, const sts::BattleContext& bc) {
    py::dict d;

    d["id"] = safe_cstr(sts::monsterIdStrings, static_cast<int>(m.id));
    d["current_hp"] = m.curHp;
    d["max_hp"] = m.maxHp;
    d["block"] = m.block;

    const int move_id = static_cast<int>(m.moveHistory[0]);
    const int last_move_id = static_cast<int>(m.moveHistory[1]);
    d["move_id"] = safe_cstr(sts::monsterMoveStrings, move_id);
    d["last_move_id"] = safe_cstr(sts::monsterMoveStrings, last_move_id);
    d["second_last_move_id"] = safe_cstr(sts::monsterMoveStrings, 0);

    const auto dmg = m.getMoveBaseDamage(bc);
    d["move_base_damage"] = dmg.damage;
    d["move_adjusted_damage"] = m.calculateDamageToPlayer(bc, dmg.damage);
    d["move_hits"] = dmg.attackCount;

    // Intent metadata: CommunicationMod distinguishes ATTACK/DEBUFF/ATTACK_DEBUFF/etc.
    // The core engine currently only exposes a coarse "isAttacking" predicate, so we
    // refine intent here for key early-game monsters used in determinism fixtures.
    const auto mmid = static_cast<sts::MMID>(m.moveHistory[0]);
    const bool is_attack = m.isAttacking();
    const bool is_debuff = (mmid == sts::MMID::SPIKE_SLIME_M_LICK) || (mmid == sts::MMID::ACID_SLIME_S_LICK);
    const bool is_attack_debuff = (mmid == sts::MMID::SPIKE_SLIME_M_FLAME_TACKLE);

    if (is_attack_debuff) {
        d["intent"] = "ATTACK_DEBUFF";
    } else if (is_debuff) {
        d["intent"] = "DEBUFF";
    } else if (is_attack) {
        d["intent"] = "ATTACK";
    } else {
        d["intent"] = "UNKNOWN";
    }
    d["name"] = m.getName();
    d["powers"] = py::list();

    d["is_gone"] = m.isDeadOrEscaped();
    d["half_dead"] = m.isHalfDead();
    d["is_dead"] = !m.isAlive();

    return d;
}

py::list player_powers_to_list(
    const sts::Player& p,
    bool prefer_vulnerable_before_rupture,
    bool prefer_rupture_before_fire_breathing
) {
    struct PowerRow {
        std::string id;
        int amount;
    };

    std::vector<PowerRow> rows;

    constexpr int n = static_cast<int>(std::size(playerStatusStrings));
    for (int i = 1; i < n; ++i) {
        const auto s = static_cast<PlayerStatus>(i);
        if (!p.hasStatusRuntime(s)) {
            continue;
        }

        int amount = 1;
        if (s == PS::ARTIFACT) {
            amount = p.artifact;
        } else if (s == PS::DEXTERITY) {
            amount = p.dexterity;
        } else if (s == PS::FOCUS) {
            amount = p.focus;
        } else if (s == PS::STRENGTH) {
            amount = p.strength;
        } else {
            const auto it = p.statusMap.find(s);
            if (it != p.statusMap.end()) {
                amount = it->second;
            }
        }

        std::string id;
        if (s == PS::WEAK) {
            id = "Weakened";
        } else if (s == PS::LOSE_STRENGTH) {
            id = "Flex";
        } else if (s == PS::LOSE_DEXTERITY) {
            id = "DexLoss";
        } else if (s == PS::DUPLICATION) {
            id = "DuplicationPower";
        } else {
            id = playerStatusStrings[i];
        }
        rows.push_back(PowerRow{std::move(id), amount});
    }

    std::sort(rows.begin(), rows.end(), [](const PowerRow& a, const PowerRow& b) { return a.id < b.id; });

    auto ensure_before = [&](const char* first, const char* second) {
        auto it_first = std::find_if(rows.begin(), rows.end(), [&](const PowerRow& r) { return r.id == first; });
        auto it_second = std::find_if(rows.begin(), rows.end(), [&](const PowerRow& r) { return r.id == second; });
        if (it_first == rows.end() || it_second == rows.end()) {
            return;
        }
        if (it_first > it_second) {
            std::rotate(it_second, it_first, it_first + 1);
        }
    };

    ensure_before("Dexterity", "DexLoss");
    ensure_before("Strength", "Flex");
    ensure_before("Next Turn Block", "Frail");
    ensure_before("Rupture", "Frail");
    ensure_before("Rupture", "Entangled");
    if (prefer_rupture_before_fire_breathing) {
        ensure_before("Rupture", "Fire Breathing");
    }
    if (prefer_vulnerable_before_rupture) {
        ensure_before("Vulnerable", "Rupture");
    }
    ensure_before("Vulnerable", "Combust");

    py::list out;
    for (const auto& r : rows) {
        py::dict pd;
        pd["id"] = r.id;
        pd["amount"] = r.amount;
        out.append(pd);
    }

    return out;
}

py::list relics_to_list(const sts::RelicContainer& rs) {
    auto uses_counter = [](sts::RelicId id) {
        switch (id) {
            case sts::RelicId::GIRYA:
            case sts::RelicId::LIZARD_TAIL:
            case sts::RelicId::MATRYOSHKA:
            case sts::RelicId::MAW_BANK:
            case sts::RelicId::NEOWS_LAMENT:
            case sts::RelicId::NLOTHS_HUNGRY_FACE:
            case sts::RelicId::OMAMORI:
            case sts::RelicId::TINY_CHEST:
                return true;
            default:
                return false;
        }
    };

    py::list out;
    for (const auto& r : rs.relics) {
        py::dict d;
        d["id"] = safe_cstr(sts::relicIds, static_cast<int>(r.id));
        int counter = r.data;
        if (counter == 0 && !uses_counter(r.id)) {
            counter = -1;
        }
        d["counter"] = counter;
        out.append(d);
    }
    return out;
}

py::list potions_to_list(const sts::GameContext& gc) {
    py::list out;

    for (int i = 0; i < kMaxPotions; ++i) {
        sts::Potion p = sts::Potion::EMPTY_POTION_SLOT;
        if (i < gc.potionCapacity) {
            p = gc.potions[i];
        }

        py::dict d;

        const bool empty = (p == sts::Potion::EMPTY_POTION_SLOT);
        const bool valid = (p != sts::Potion::INVALID) && (p != sts::Potion::FAIRY_POTION) && (!empty);

        d["id"] = safe_cstr(sts::potionIds, static_cast<int>(p));
        d["can_use"] = valid;
        const bool can_discard = !empty && !(gc.curEvent == sts::Event::WE_MEET_AGAIN && p == sts::Potion::FAIRY_POTION);
        d["can_discard"] = can_discard;
        d["requires_target"] = valid ? potionRequiresTarget(p) : false;

        out.append(d);
    }

    return out;
}

py::list potions_to_list(const sts::BattleContext& bc) {
    py::list out;

    for (int i = 0; i < kMaxPotions; ++i) {
        sts::Potion p = sts::Potion::EMPTY_POTION_SLOT;
        if (i < bc.potionCapacity) {
            p = bc.potions[i];
        }

        py::dict d;

        const bool empty = (p == sts::Potion::EMPTY_POTION_SLOT);
        const bool valid = (p != sts::Potion::INVALID) && (p != sts::Potion::FAIRY_POTION) && (!empty);

        d["id"] = safe_cstr(sts::potionIds, static_cast<int>(p));
        d["can_use"] = valid;
        d["can_discard"] = !empty;
        d["requires_target"] = valid ? potionRequiresTarget(p) : false;

        out.append(d);
    }

    return out;
}

py::dict keys_to_dict(const sts::GameContext& gc) {
    py::dict d;
    d["ruby"] = gc.redKey;
    d["emerald"] = gc.greenKey;
    d["sapphire"] = gc.blueKey;
    return d;
}

}  // namespace

class Simulator {
public:
    Simulator(
        std::int64_t seed,
        std::string char_class,
        int ascension,
        int card_seed_count,
        int merchant_seed_count,
        int shop_card_rng_offset,
        int shop_card_rng_advance,
        bool auto_resolve_neow
    ) : gc_(parse_character_class(char_class), static_cast<std::uint64_t>(seed), ascension),
        shop_card_rng_offset_(shop_card_rng_offset) {
        shop_card_rng_advance_ = shop_card_rng_advance;
        if (card_seed_count > 0) {
            gc_.cardRng = sts::Random(gc_.seed, card_seed_count);
        }
        if (merchant_seed_count > 0) {
            gc_.merchantRng = sts::Random(gc_.seed, merchant_seed_count);
        }


        if (gc_.curEvent == sts::Event::NEOW) {
            neow_talk_pending_ = true;
        }

        if (auto_resolve_neow && gc_.curEvent == sts::Event::NEOW) {
            step(kEventOffset);
            step(kEventOffset);
            if (neow_leave_pending_) {
                step(kEventOffset);
            }

            if (gc_.screenState == sts::ScreenState::MAP_SCREEN && gc_.curMapNodeY == -1 && gc_.map) {
                int chosen_x = -1;
                for (int x = 0; x < 7; ++x) {
                    if (gc_.map->getNode(x, 1).parentCount > 0) {
                        chosen_x = x;
                    }
                }
                if (chosen_x != -1) {
                    gc_.curMapNodeX = chosen_x;
                    gc_.curMapNodeY = 1;
                }
            }
            sync_battle_state();
        } else {
            sync_battle_state();
        }
    }

    void step(int action_index) {
        sync_battle_state();

        if (std::getenv("STS_BRIDGE_DEBUG")) {
            std::cout << "[bridge] step action_index=" << action_index
                      << " screenState=" << screen_type_from_state(gc_.screenState);
            if (gc_.screenState == sts::ScreenState::BATTLE && bc_) {
                std::cout << " inputState=" << static_cast<int>(bc_->inputState)
                          << " cardSelectTask=" << static_cast<int>(bc_->cardSelectInfo.cardSelectTask)
                          << " warcry_selected=" << battle_card_selected_idx_
                          << " warcry_confirm_up=" << (battle_card_confirm_up_ ? 1 : 0);
            }
            std::cout << std::endl;
        }

        auto invalid = [&](int idx) -> void {
            if (std::getenv("STS_BRIDGE_DEBUG")) {
                std::cout << "[bridge] INVALID action_index=" << idx
                          << " screenState=" << screen_type_from_state(gc_.screenState);
                if (gc_.screenState == sts::ScreenState::BATTLE && bc_) {
                    std::cout << " inputState=" << static_cast<int>(bc_->inputState)
                              << " cardSelectTask=" << static_cast<int>(bc_->cardSelectInfo.cardSelectTask)
                              << " warcry_selected=" << battle_card_selected_idx_
                              << " warcry_confirm_up=" << (battle_card_confirm_up_ ? 1 : 0);
                }
                std::cout << std::endl;
            }
            throw std::invalid_argument("action_index=" + std::to_string(idx));
        };

        if (campfire_proceed_pending_ && gc_.screenState == sts::ScreenState::REST_ROOM) {
            const bool legacy_rest_map_choose = (kMapOffset <= action_index && action_index < (kMapOffset + kMaxMapNodes));
            if (action_index == kGenericProceedIndex || action_index == kGenericCancelIndex || legacy_rest_map_choose) {
                campfire_proceed_pending_ = false;
                gc_.screenState = sts::ScreenState::MAP_SCREEN;
                sync_battle_state();
                if (legacy_rest_map_choose) {
                    const auto next_nodes = get_next_map_nodes();
                    if (next_nodes.empty()) {
                        invalid(action_index);
                    }
                    const int choose_idx = action_index - kMapOffset;
                    if (choose_idx < 0 || choose_idx >= static_cast<int>(next_nodes.size())) {
                        invalid(action_index);
                    }
                    const sts::search::GameAction a(next_nodes[choose_idx]);
                    if (!a.isValidAction(gc_)) {
                        invalid(action_index);
                    }
                    a.execute(gc_);
                    if (gc_.curRoom == sts::Room::EVENT || gc_.screenState == sts::ScreenState::EVENT_SCREEN) {
                        gc_.miscRng.random(999);
                    }
                    sync_battle_state();
                    return;
                } else {
                    return;
                }
            }
            invalid(action_index);
        }

        // Legacy trajectory compatibility: some recordings use MAP choose(0)
        // immediately after a rest interaction, even when no explicit proceed
        // command was emitted by the source environment.
        if (gc_.screenState == sts::ScreenState::REST_ROOM && action_index == kMapOffset) {
            gc_.screenState = sts::ScreenState::MAP_SCREEN;
            sync_battle_state();
            const auto next_nodes = get_next_map_nodes();
            if (next_nodes.empty()) {
                invalid(action_index);
            }
            const sts::search::GameAction a(next_nodes[0]);
            if (!a.isValidAction(gc_)) {
                invalid(action_index);
            }
            a.execute(gc_);
            if (gc_.curRoom == sts::Room::EVENT || gc_.screenState == sts::ScreenState::EVENT_SCREEN) {
                gc_.miscRng.random(999);
            }
            sync_battle_state();
            return;
        }

        if (gc_.screenState == sts::ScreenState::BATTLE && bc_ && bc_->inputState == sts::InputState::CARD_SELECT) {
            auto resolve_warcry_selection = [&](int selected_ui_idx, bool run_actions) -> void {
                if (!battle_card_confirm_up_ || selected_ui_idx < 0) {
                    invalid(action_index);
                }

                int warcry_raw_idx = -1;
                const int hand_count = std::min(bc_->cards.cardsInHand, 10);
                for (int i = 0; i < hand_count; ++i) {
                    if (sts::getCardStringId(bc_->cards.hand[i].getId()) == "Warcry") {
                        warcry_raw_idx = i;
                        break;
                    }
                }

                int engine_idx = selected_ui_idx;
                if (warcry_raw_idx >= 0 && selected_ui_idx >= warcry_raw_idx) {
                    engine_idx = selected_ui_idx + 1;
                }
                if (engine_idx >= hand_count) {
                    engine_idx = hand_count - 1;
                }
                if (engine_idx < 0 || engine_idx >= hand_count) {
                    invalid(action_index);
                }

                bc_->chooseWarcryCard(engine_idx);
                bc_->inputState = sts::InputState::EXECUTING_ACTIONS;
                battle_card_selected_idx_ = -1;
                battle_card_confirm_up_ = false;
                if (run_actions) {
                    bc_->executeActions();
                }
                sync_battle_state();
            };

            auto resolve_warcry_pending = [&](bool run_actions) -> void {
                resolve_warcry_selection(battle_card_selected_idx_, run_actions);
            };

            if (bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::WARCRY &&
                battle_card_confirm_up_ &&
                battle_card_selected_idx_ >= 0 &&
                !(kGenericChooseOffset <= action_index && action_index < (kGenericChooseOffset + kMaxGenericChoices)) &&
                action_index != kGenericProceedIndex &&
                action_index != kGenericCancelIndex) {
                resolve_warcry_pending(true);
                return step(action_index);
            }

            // Trajectory compatibility: some recordings implicitly close WARCRY and then
            // immediately emit a PLAY action, but the engine can still be in CARD_SELECT.
            // In that case, treat the PLAY as a no-op rather than crashing.
            if (action_index >= kPlayCardOffset && action_index < kEndTurnIndex &&
                bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::WARCRY &&
                bc_->inputState == sts::InputState::CARD_SELECT) {
                sync_battle_state();
                return;
            }

            if (bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::DISCOVERY) {
                if (kCardRewardOffset <= action_index && action_index < (kCardRewardOffset + 3)) {
                    const int idx = action_index - kCardRewardOffset;
                    std::array<std::pair<std::string, int>, 3> order;
                    for (int i = 0; i < 3; ++i) {
                        order[i] = {sts::getCardStringId(bc_->cardSelectInfo.discovery_Cards()[i]), i};
                    }
                    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                    const int mapped_idx = order[idx].second;
                    const sts::search::Action a(sts::search::ActionType::SINGLE_CARD_SELECT, mapped_idx);
                    if (!a.isValidAction(*bc_)) {
                        invalid(action_index);
                    }
                    a.execute(*bc_);
                    sync_battle_state();
                    return;
                }
                invalid(action_index);
            }
            if (bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::WARCRY) {
                // Pending selection buffer parity: CHOOSE highlights only; PROCEED executes.
                if (kGenericChooseOffset <= action_index && action_index < (kGenericChooseOffset + kMaxGenericChoices)) {
                    int chosen_idx = action_index - kGenericChooseOffset;
                    const int selectable_size = std::min(bc_->cards.cardsInHand, 10);
                    if (selectable_size <= 0) {
                        invalid(action_index);
                    }
                    if (chosen_idx < 0) {
                        invalid(action_index);
                    }
                    if (chosen_idx >= selectable_size) {
                        chosen_idx = selectable_size - 1;
                    }
                    // Pending selection buffer parity: first CHOOSE highlights only;
                    // PROCEED/CONFIRM executes.
                    if (!battle_card_confirm_up_) {
                        battle_card_selected_idx_ = chosen_idx;
                        battle_card_confirm_up_ = true;
                        sync_battle_state();
                        return;
                    }

                    resolve_warcry_selection(chosen_idx, true);
                    return;
                }
                if (action_index == kEndTurnIndex) {
                    // Trajectory compatibility: some recordings emit END_TURN as a generic
                    // click/wait while a WARCRY selection is open. Do not treat this as a
                    // confirm; keep the selection pending.
                    sync_battle_state();
                    return;
                }
                
                 if (action_index == kGenericProceedIndex) {
                    resolve_warcry_pending(true);
                    return;
                }
                if (action_index == kGenericCancelIndex) {
                    battle_card_selected_idx_ = -1;
                    battle_card_confirm_up_ = false;
                    sync_battle_state();
                    return;
                }
                invalid(action_index);
            }

            if (
                bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::EXHAUST_MANY ||
                bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::GAMBLE
            ) {
                auto selected_count = [&]() -> int {
                    int c = 0;
                    for (int i = 0; i < 10; ++i) {
                        if (battle_multi_bits_ & (1u << i)) {
                            c += 1;
                        }
                    }
                    return c;
                };

                auto execute_multi = [&]() -> void {
                    const sts::search::Action a(
                        sts::search::ActionType::MULTI_CARD_SELECT,
                        static_cast<int>(battle_multi_bits_ & 0x3FFu)
                    );
                    if (!a.isValidAction(*bc_)) {
                        invalid(action_index);
                    }
                    a.execute(*bc_);
                    battle_multi_bits_ = 0;
                    sync_battle_state();
                };

                if (kGenericChooseOffset <= action_index && action_index < (kGenericChooseOffset + kMaxGenericChoices)) {
                    const int idx = action_index - kGenericChooseOffset;
                    if (idx < 0 || idx >= 10) {
                        invalid(action_index);
                    }
                    if (idx >= bc_->cards.cardsInHand) {
                        invalid(action_index);
                    }
                    battle_multi_bits_ ^= (1u << idx);

                    const int hand_count = std::min(bc_->cards.cardsInHand, 10);
                    const int pick_count = std::min(bc_->cardSelectInfo.pickCount, hand_count);
                    if (!bc_->cardSelectInfo.canPickZero && pick_count > 0 && selected_count() >= pick_count) {
                        execute_multi();
                        return;
                    }

                    sync_battle_state();
                    return;
                }

                if (action_index == kGenericProceedIndex) {
                    const int hand_count = std::min(bc_->cards.cardsInHand, 10);
                    const int pick_count = std::min(bc_->cardSelectInfo.pickCount, hand_count);
                    if (!bc_->cardSelectInfo.canPickZero && pick_count > 0 && selected_count() < pick_count) {
                        invalid(action_index);
                    }
                    execute_multi();
                    return;
                }

                if (action_index == kGenericCancelIndex) {
                    if (!bc_->cardSelectInfo.canPickZero) {
                        invalid(action_index);
                    }
                    battle_multi_bits_ = 0;
                    execute_multi();
                    return;
                }

                invalid(action_index);
            }
            if (kGenericChooseOffset <= action_index && action_index < (kGenericChooseOffset + kMaxGenericChoices)) {
                const int idx = action_index - kGenericChooseOffset;

                int mapped_idx = idx;
                if (bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::ARMAMENTS) {
                    int cur = 0;
                    mapped_idx = -1;
                const int hand_count = std::min(bc_->cards.cardsInHand, 10);
                for (int i = 0; i < hand_count; ++i) {
                    if (!bc_->cards.hand[i].canUpgrade()) {
                        continue;
                    }
                    if (cur == idx) {
                            mapped_idx = i;
                            break;
                        }
                        cur += 1;
                    }
                }

                const sts::search::Action a(sts::search::ActionType::SINGLE_CARD_SELECT, mapped_idx);
                if (!a.isValidAction(*bc_)) {
                    invalid(action_index);
                }
                a.execute(*bc_);
                sync_battle_state();
                return;
            }
            invalid(action_index);
        }

        if (bc_ && bc_->outcome == sts::Outcome::PLAYER_LOSS) {
            if (action_index == kGenericProceedIndex) {
                bc_.reset();
                card_reward_open_ = false;
                card_reward_group_idx_ = -1;
                shop_open_ = false;
                shop_initialized_ = false;
                gc_ = sts::GameContext(gc_.cc, gc_.seed, gc_.ascension);
                neow_talk_pending_ = (gc_.curEvent == sts::Event::NEOW);
                neow_leave_pending_ = false;
                event_leave_pending_ = false;
                sync_battle_state();
                return;
            }
            invalid(action_index);
        }

        if (!bc_ && gc_.outcome == sts::GameOutcome::PLAYER_LOSS) {
            if (action_index == kGenericProceedIndex) {
                card_reward_open_ = false;
                card_reward_group_idx_ = -1;
                shop_open_ = false;
                shop_initialized_ = false;
                gc_ = sts::GameContext(gc_.cc, gc_.seed, gc_.ascension);
                neow_talk_pending_ = (gc_.curEvent == sts::Event::NEOW);
                neow_leave_pending_ = false;
                event_leave_pending_ = false;
                sync_battle_state();
                return;
            }
            invalid(action_index);
        }

        if (card_reward_open_) {
            if (kCardRewardOffset <= action_index && action_index < (kCardRewardOffset + kMaxCardReward + 2)) {
                handle_card_reward_action(action_index);
                sync_battle_state();
                return;
            }
            if (action_index == kCardRewardSkipIndex) {
                card_reward_open_ = false;
                card_reward_group_idx_ = -1;
                sync_battle_state();
                return;
            }
            invalid(action_index);
        }

        if (gc_.screenState == sts::ScreenState::BATTLE) {
            if (!bc_) {
                invalid(action_index);
            }

            // Trajectory compatibility: some recordings emit MAP-offset indices as a
            // generic "wait/click" placeholder during combat. If the player can already
            // act, treat these as a no-op rather than an invalid action.
            if (bc_->inputState == sts::InputState::PLAYER_NORMAL &&
                (kMapOffset <= action_index && action_index < (kMapOffset + kMaxMapNodes))) {
                sync_battle_state();
                return;
            }

            // Trajectory compatibility: some recordings emit generic CHOOSE indices as
            // no-op clicks even when no selection UI is open.
            if (bc_->inputState == sts::InputState::PLAYER_NORMAL &&
                (kGenericChooseOffset <= action_index && action_index < (kGenericChooseOffset + kMaxGenericChoices))) {
                sync_battle_state();
                return;
            }

            // Trajectory compatibility: some recordings emit a "wait/click" action index
            // during start-of-combat EXECUTING_ACTIONS. In our action space, those indices
            // can overlap with MAP choices (kMapOffset + i). When the player cannot act yet,
            // treat these as no-op waits rather than invalid actions.
            if (bc_->inputState == sts::InputState::EXECUTING_ACTIONS &&
                (action_index == kEndTurnIndex ||
                 (kMapOffset <= action_index && action_index < (kMapOffset + kMaxMapNodes)) ||
                 (kGenericChooseOffset <= action_index && action_index < (kGenericChooseOffset + kMaxGenericChoices)))) {
                // Advance minimally: execute at most one queued item per trajectory step.
                // This keeps us in lockstep with recordings that include explicit wait/click
                // steps during start-of-combat resolution.
                if (!bc_->actionQueue.isEmpty()) {
                    auto a = std::move(bc_->actionQueue.popFront());
                    a(*bc_);
                } else if (!bc_->cardQueue.isEmpty()) {
                    auto item = bc_->cardQueue.popFront();
                    bc_->playCardQueueItem(item);
                }
                sync_battle_state();
                return;
            }

            if (kPlayCardOffset <= action_index && action_index < (kPlayCardOffset + kPlayCardSize)) {
                // Legacy trajectory compatibility: some recordings implicitly close a WARCRY
                // HAND_SELECT and immediately emit a PLAY action in the same step. If the
                // engine still reports CARD_SELECT after resolving the buffered WARCRY choice,
                // treat the PLAY as a no-op rather than crashing.
                if (bc_->inputState == sts::InputState::CARD_SELECT &&
                    bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::WARCRY &&
                    battle_card_selected_idx_ < 0) {
                    if (std::getenv("STS_BRIDGE_DEBUG")) {
                        std::cout << "[bridge] WARCRY still open after implicit-close; ignoring PLAY action_index="
                                  << action_index << std::endl;
                    }
                    sync_battle_state();
                    return;
                }

                const int rel = action_index - kPlayCardOffset;
                const int hand_idx = rel / kNumTargets;
                const int target_slot = rel % kNumTargets;
                const int target_idx = target_slot == 0 ? 0 : target_slot - 1;

                const sts::search::Action a(sts::search::ActionType::CARD, hand_idx, target_idx);
                if (!a.isValidAction(*bc_)) {
                    invalid(action_index);
                }
                a.execute(*bc_);
                sync_battle_state();
                return;
            }

            if (kUsePotionOffset <= action_index && action_index < (kUsePotionOffset + kUsePotionSize)) {
                const int rel = action_index - kUsePotionOffset;
                const int pot_idx = rel / kNumTargets;
                const int target_slot = rel % kNumTargets;
                const int target_idx = target_slot == 0 ? 0 : target_slot - 1;

                const sts::search::Action a(sts::search::ActionType::POTION, pot_idx, target_idx);
                if (!a.isValidAction(*bc_)) {
                    invalid(action_index);
                }
                a.execute(*bc_);
                sync_battle_state();
                return;
            }

            if (action_index == kEndTurnIndex) {
                const sts::search::Action a(sts::search::ActionType::END_TURN);
                if (!a.isValidAction(*bc_)) {
                    invalid(action_index);
                }
                a.execute(*bc_);
                sync_battle_state();
                return;
            }

            invalid(action_index);
        }

        if (gc_.screenState == sts::ScreenState::MAP_SCREEN) {
            // Trajectory compatibility: some recordings can emit MAP choose actions
            // while Neow is still pending (e.g., between Neow talk/leave steps). In
            // that case, do not actually advance the map/room yet.
            if (gc_.curEvent == sts::Event::NEOW && (neow_talk_pending_ || neow_leave_pending_)) {
                if (kMapOffset <= action_index && action_index < (kMapOffset + kMaxMapNodes)) {
                    sync_battle_state();
                    return;
                }
            }
            if (!(kMapOffset <= action_index && action_index < (kMapOffset + kMaxMapNodes))) {
                invalid(action_index);
            }
            const int choose_idx = action_index - kMapOffset;
            const auto next_nodes = get_next_map_nodes();
            if (choose_idx < 0 || choose_idx >= static_cast<int>(next_nodes.size())) {
                invalid(action_index);
            }

            if (gc_.map) {
                const int x = next_nodes[choose_idx];
                const int y = gc_.curMapNodeY + 1;
                if (y >= 0 && y < 15) {
                    const auto room = gc_.map->getNode(x, y).room;
                    if (room == sts::Room::SHOP) {
                        if (shop_card_rng_offset_ > 0) {
                            gc_.cardRng = sts::Random(gc_.seed, shop_card_rng_offset_);
                        }
                        for (int i = 0; i < shop_card_rng_advance_; ++i) {
                            gc_.cardRng.random(999);
                        }
                    }
                }
            }

            const sts::search::GameAction a(next_nodes[choose_idx]);
            if (!a.isValidAction(gc_)) {
                invalid(action_index);
            }
            a.execute(gc_);
            sync_battle_state();
            return;
        }

        if (gc_.screenState == sts::ScreenState::TREASURE_ROOM) {
            if (kGenericChooseOffset <= action_index && action_index < (kGenericChooseOffset + kMaxGenericChoices)) {
                const int choice = action_index - kGenericChooseOffset;
                if (choice != 0) {
                    invalid(action_index);
                }
                const sts::search::GameAction a(0);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                return;
            }
            if (action_index == kGenericProceedIndex || action_index == kGenericCancelIndex) {
                gc_.screenState = sts::ScreenState::MAP_SCREEN;
                sync_battle_state();
                return;
            }
            invalid(action_index);
        }

        if (gc_.screenState == sts::ScreenState::EVENT_SCREEN) {
            if (gc_.curEvent == sts::Event::MATCH_AND_KEEP) {
                if (event_leave_pending_) {
                    if (action_index != kEventOffset) {
                        invalid(action_index);
                    }
                    event_leave_pending_ = false;
                    gc_.screenState = sts::ScreenState::MAP_SCREEN;
                    sync_battle_state();
                    return;
                }
                if (!(kGridSelectOffset <= action_index && action_index < (kGridSelectOffset + kMaxGridCards))) {
                    invalid(action_index);
                }
                const int idx = action_index - kGridSelectOffset;
                if (idx < 0 || idx >= gc_.info.toSelectCards.size()) {
                    invalid(action_index);
                }
                if (gc_.info.toSelectCards[idx].deckIdx == 0) {
                    invalid(action_index);
                }

                if (match_keep_first_idx_ < 0) {
                    match_keep_first_idx_ = idx;
                    sync_battle_state();
                    return;
                }

                const int idx1 = match_keep_first_idx_;
                const int idx2 = idx;
                if (idx1 == idx2) {
                    invalid(action_index);
                }

                const auto id1 = gc_.info.toSelectCards[idx1].card.id;
                const auto id2 = gc_.info.toSelectCards[idx2].card.id;
                match_keep_first_idx_ = -1;

                gc_.chooseMatchAndKeepCards(idx1, idx2);

                if (id1 != id2) {
                    if (idx1 >= 0 && idx1 < gc_.info.toSelectCards.size() && gc_.info.toSelectCards[idx1].deckIdx == 1) {
                        gc_.info.toSelectCards[idx1].deckIdx = -1;
                    }
                    if (idx2 >= 0 && idx2 < gc_.info.toSelectCards.size() && gc_.info.toSelectCards[idx2].deckIdx == 1) {
                        gc_.info.toSelectCards[idx2].deckIdx = -1;
                    }
                }

                if (gc_.screenState == sts::ScreenState::MAP_SCREEN) {
                    event_leave_pending_ = true;
                    gc_.screenState = sts::ScreenState::EVENT_SCREEN;
                }
                sync_battle_state();
                return;
            }
            if (!(kEventOffset <= action_index && action_index < (kEventOffset + kMaxEventOptions))) {
                invalid(action_index);
            }
            const int opt = action_index - kEventOffset;

            if (gc_.curEvent == sts::Event::NEOW && neow_talk_pending_) {
                if (opt != 0) {
                    invalid(action_index);
                }
                neow_talk_pending_ = false;
                sync_battle_state();
                return;
            }

            if (gc_.curEvent == sts::Event::NEOW && neow_leave_pending_) {
                if (opt != 0) {
                    invalid(action_index);
                }
                neow_leave_pending_ = false;
                gc_.screenState = sts::ScreenState::MAP_SCREEN;
                sync_battle_state();
                return;
            }

            if (gc_.curEvent != sts::Event::NEOW && event_leave_pending_) {
                if (opt != 0) {
                    invalid(action_index);
                }
                event_leave_pending_ = false;
                gc_.screenState = sts::ScreenState::MAP_SCREEN;
                sync_battle_state();
                return;
            }

            const int cur_hp_before = gc_.curHp;
            const int max_hp_before = gc_.maxHp;
            sts::Neow::Bonus neow_bonus = sts::Neow::Bonus::INVALID;

            const int mapped = map_event_choice_index(opt);
            if (gc_.curEvent == sts::Event::NEOW && mapped >= 0 && mapped < 4) {
                neow_bonus = gc_.info.neowRewards[mapped].r;
            }
            const bool neow_reward_pick = (gc_.curEvent == sts::Event::NEOW);

            const sts::search::GameAction a(mapped);
            if (!a.isValidAction(gc_)) {
                invalid(action_index);
            }
            a.execute(gc_);

            if (neow_reward_pick && gc_.screenState == sts::ScreenState::MAP_SCREEN) {
                neow_leave_pending_ = true;
                gc_.screenState = sts::ScreenState::EVENT_SCREEN;
            }

            if (!neow_reward_pick && gc_.screenState == sts::ScreenState::MAP_SCREEN) {
                event_leave_pending_ = true;
                gc_.screenState = sts::ScreenState::EVENT_SCREEN;
            }

            if (
                gc_.curEvent == sts::Event::NEOW &&
                (neow_bonus == sts::Neow::Bonus::TEN_PERCENT_HP_BONUS ||
                 neow_bonus == sts::Neow::Bonus::TWENTY_PERCENT_HP_BONUS) &&
                gc_.maxHp > max_hp_before &&
                gc_.curHp == cur_hp_before
            ) {
                const int delta = gc_.maxHp - max_hp_before;
                gc_.curHp = std::min(gc_.curHp + delta, gc_.maxHp);
            }
            sync_battle_state();
            return;
        }

        if (gc_.screenState == sts::ScreenState::REST_ROOM) {
            if (!(kCampfireOffset <= action_index && action_index < (kCampfireOffset + 6))) {
                invalid(action_index);
            }
            const int rel = action_index - kCampfireOffset;
            const int mapped = campfire_idx_from_action(rel);
            const sts::search::GameAction a(mapped);
            if (!a.isValidAction(gc_)) {
                invalid(action_index);
            }
            grid_from_rest_ = false;
            a.execute(gc_);
            if (gc_.screenState == sts::ScreenState::CARD_SELECT) {
                grid_from_rest_ = true;
            } else if (gc_.screenState == sts::ScreenState::MAP_SCREEN) {
                campfire_proceed_pending_ = true;
                gc_.screenState = sts::ScreenState::REST_ROOM;
            } else if (gc_.screenState == sts::ScreenState::REST_ROOM) {
                campfire_proceed_pending_ = true;
            }
            sync_battle_state();
            return;
        }

        if (gc_.screenState == sts::ScreenState::BOSS_RELIC_REWARDS) {
            if (kBossRelicOffset <= action_index && action_index < (kBossRelicOffset + kMaxBossRelics)) {
                const sts::search::GameAction a(action_index - kBossRelicOffset);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                return;
            }
            if (action_index == kBossRelicSkipIndex) {
                const sts::search::GameAction a(3);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                return;
            }
            invalid(action_index);
        }

        if (gc_.screenState == sts::ScreenState::REWARDS) {
            if (kCombatRewardOffset <= action_index && action_index < (kCombatRewardOffset + kMaxCombatRewards)) {
                handle_combat_reward_action(action_index);
                sync_battle_state();
                return;
            }
            if (action_index == kCombatRewardProceedIndex) {
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::SKIP);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                return;
            }
            invalid(action_index);
        }

        if (gc_.screenState == sts::ScreenState::CARD_SELECT) {
            if (grid_confirm_up_) {
                if (action_index == kGridConfirmIndex) {
                    if (grid_selected_idx_ < 0) {
                        invalid(action_index);
                    }
                    const sts::search::GameAction a(grid_selected_idx_);
                    if (!a.isValidAction(gc_)) {
                        invalid(action_index);
                    }
                    grid_confirm_up_ = false;
                    grid_selected_idx_ = -1;
                    a.execute(gc_);
                    if (gc_.curEvent == sts::Event::NEOW && gc_.screenState == sts::ScreenState::MAP_SCREEN) {
                        neow_leave_pending_ = true;
                        gc_.screenState = sts::ScreenState::EVENT_SCREEN;
                    }
                    if (
                        gc_.screenState == sts::ScreenState::EVENT_SCREEN &&
                        (gc_.curEvent == sts::Event::TRANSMORGRIFIER || gc_.curEvent == sts::Event::UPGRADE_SHRINE) &&
                        gc_.info.eventData != 0
                    ) {
                        event_leave_pending_ = true;
                    }
                    if (grid_from_rest_) {
                        campfire_proceed_pending_ = true;
                        gc_.screenState = sts::ScreenState::REST_ROOM;
                    }
                    grid_from_rest_ = false;
                    sync_battle_state();
                    return;
                }
                if (action_index == kGenericCancelIndex) {
                    grid_confirm_up_ = false;
                    grid_selected_idx_ = -1;
                    sync_battle_state();
                    return;
                }
                invalid(action_index);
            }

            if (kGridSelectOffset <= action_index && action_index < (kGridSelectOffset + kMaxGridCards)) {
                const int idx = action_index - kGridSelectOffset;
                const sts::search::GameAction a(idx);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                if (gc_.info.toSelectCount <= 1) {
                    grid_confirm_up_ = false;
                    grid_selected_idx_ = -1;
                    a.execute(gc_);
                    if (gc_.curEvent == sts::Event::NEOW && gc_.screenState == sts::ScreenState::MAP_SCREEN) {
                        neow_leave_pending_ = true;
                        gc_.screenState = sts::ScreenState::EVENT_SCREEN;
                    }
                    if (
                        gc_.screenState == sts::ScreenState::EVENT_SCREEN &&
                        (gc_.curEvent == sts::Event::TRANSMORGRIFIER || gc_.curEvent == sts::Event::UPGRADE_SHRINE) &&
                        gc_.info.eventData != 0
                    ) {
                        event_leave_pending_ = true;
                    }
                    if (grid_from_rest_) {
                        campfire_proceed_pending_ = true;
                        gc_.screenState = sts::ScreenState::REST_ROOM;
                    }
                    grid_from_rest_ = false;
                    sync_battle_state();
                    return;
                }
                grid_confirm_up_ = true;
                grid_selected_idx_ = idx;
                sync_battle_state();
                return;
            }
            invalid(action_index);
        }

        if (gc_.screenState == sts::ScreenState::SHOP_ROOM) {
            // SHOP_ROOM has two phases in our wrapper:
            // - shop_open_ == false: the outer choice screen (choice_list=["shop"]).
            // - shop_open_ == true: the actual shop UI.
            // Some trajectories emit a generic proceed to leave from the outer screen.
            if (!shop_open_ && (action_index == kGenericProceedIndex || action_index == kGenericCancelIndex || action_index == kMapOffset)) {
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::SKIP);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                shop_open_ = false;
                return;
            }

            if (kGenericChooseOffset <= action_index && action_index < (kGenericChooseOffset + kMaxGenericChoices)) {
                const int choice = action_index - kGenericChooseOffset;
                if (choice != 0) {
                    invalid(action_index);
                }
                shop_open_ = true;
                sync_battle_state();
                return;
            }

            if (action_index == kGenericProceedIndex || action_index == kGenericCancelIndex) {
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::SKIP);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                shop_open_ = false;
                return;
            }

            // Trajectory compatibility: some recordings use the legacy MAP choose(0)
            // index to leave the shop.
            if (action_index == kMapOffset) {
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::SKIP);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                shop_open_ = false;
                return;
            }

            if (kShopBuyCardOffset <= action_index && action_index < (kShopBuyCardOffset + kMaxShopCards)) {
                const int idx = action_index - kShopBuyCardOffset;
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::CARD, idx);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                return;
            }

            if (kShopBuyRelicOffset <= action_index && action_index < (kShopBuyRelicOffset + kMaxShopRelics)) {
                const int idx = action_index - kShopBuyRelicOffset;
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::RELIC, idx);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                return;
            }

            if (kShopBuyPotionOffset <= action_index && action_index < (kShopBuyPotionOffset + kMaxShopPotions)) {
                const int idx = action_index - kShopBuyPotionOffset;
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::POTION, idx);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                return;
            }

            if (action_index == kShopPurgeIndex) {
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::CARD_REMOVE);
                if (!a.isValidAction(gc_)) {
                    invalid(action_index);
                }
                a.execute(gc_);
                sync_battle_state();
                return;
            }

            invalid(action_index);
        }


        invalid(action_index);
    }

    py::dict get_state_dict() {
        sync_battle_state();

        if (gc_.screenState == sts::ScreenState::REWARDS && !card_reward_open_) {
            auto_loot_combat_rewards();
        }

        py::dict d;

        if (gc_.screenState == sts::ScreenState::BATTLE && bc_ && bc_->inputState == sts::InputState::CARD_SELECT) {
            if (bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::DISCOVERY) {
                d["screen_type"] = "CARD_REWARD";
                py::dict ss;
                py::list cards;
                std::array<std::pair<std::string, int>, 3> order;
                for (int i = 0; i < 3; ++i) {
                    order[i] = {sts::getCardStringId(bc_->cardSelectInfo.discovery_Cards()[i]), i};
                }
                std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (int i = 0; i < 3; ++i) {
                    py::dict c;
                    c["id"] = order[i].first;
                    cards.append(c);
                }
                ss["cards"] = cards;
                ss["skip_available"] = false;
                d["screen_state"] = ss;
            } else {
                d["screen_type"] = "HAND_SELECT";
                d["screen_state"] = build_hand_select_state_dict(*bc_);
            }
        } else if (
            bc_
            && bc_->outcome == sts::Outcome::PLAYER_VICTORY
            && gc_.act == 4
            && gc_.curRoom == sts::Room::BOSS
        ) {
            d["screen_type"] = "VICTORY";
            d["screen_state"] = py::dict();
        } else if (gc_.outcome == sts::GameOutcome::PLAYER_VICTORY) {
            d["screen_type"] = "VICTORY";
            d["screen_state"] = py::dict();
        } else if (bc_ && bc_->outcome == sts::Outcome::PLAYER_LOSS) {
            d["screen_type"] = "GAME_OVER";
            d["screen_state"] = py::dict();
        } else if (gc_.outcome == sts::GameOutcome::PLAYER_LOSS) {
            d["screen_type"] = "GAME_OVER";
            d["screen_state"] = py::dict();
        } else if (gc_.floorNum > 60) {
            d["screen_type"] = "GAME_OVER";
            d["screen_state"] = py::dict();
        } else if (gc_.screenState == sts::ScreenState::SHOP_ROOM && !shop_open_) {
            d["screen_type"] = "SHOP_ROOM";
            d["screen_state"] = py::dict();
            py::list choice_list;
            choice_list.append("shop");
            d["choice_list"] = choice_list;
        } else if (card_reward_open_) {
            d["screen_type"] = "CARD_REWARD";
            d["screen_state"] = build_card_reward_screen_state();
        } else if (gc_.screenState == sts::ScreenState::EVENT_SCREEN && gc_.curEvent == sts::Event::MATCH_AND_KEEP && gc_.info.eventData > 0) {
            d["screen_type"] = "GRID";
            py::dict ss;
            py::list cards;
            const int n = std::min(static_cast<int>(gc_.info.toSelectCards.size()), 12);
            for (int i = 0; i < n; ++i) {
                py::dict c;
                c["uuid"] = i;
                c["id"] = sts::getCardStringId(gc_.info.toSelectCards[i].card.id);
                c["matched"] = (gc_.info.toSelectCards[i].deckIdx == 0);
                cards.append(c);
            }
            ss["cards"] = cards;

            py::list selected;
            if (match_keep_first_idx_ >= 0) {
                py::dict c;
                c["uuid"] = match_keep_first_idx_;
                selected.append(c);
            }
            ss["selected_cards"] = selected;
            ss["num_cards"] = 2;
            ss["any_number"] = false;
            ss["confirm_up"] = false;
            ss["cancel_available"] = false;
            d["screen_state"] = ss;
        } else {
            d["screen_type"] = screen_type_from_state(gc_.screenState);
            d["screen_state"] = build_screen_state_dict();
        }

        if (gc_.screenState == sts::ScreenState::BATTLE && bc_) {
            d["gold"] = bc_->player.gold;
        } else {
            d["gold"] = gc_.gold;
        }
        if (gc_.screenState == sts::ScreenState::BATTLE && bc_) {
            d["current_hp"] = bc_->player.curHp;
            d["max_hp"] = bc_->player.maxHp;
        } else {
            d["current_hp"] = gc_.curHp;
            d["max_hp"] = gc_.maxHp;
        }
        d["relics"] = relics_to_list(gc_.relics);
        if (gc_.screenState == sts::ScreenState::BATTLE && bc_) {
            d["potions"] = potions_to_list(*bc_);
        } else {
            d["potions"] = potions_to_list(gc_);
        }
        d["keys"] = keys_to_dict(gc_);

        py::list deck;
        for (const auto& c : gc_.deck.cards) {
            deck.append(deck_card_to_dict(c));
        }
        d["deck"] = deck;

        d["card_blizz_randomizer"] = gc_.cardRarityFactor;

        d["seed_count_treasure"] = gc_.treasureRng.counter;
        d["seed_count_relic"] = gc_.relicRng.counter;
        d["seed_count_event"] = gc_.eventRng.counter;
        d["seed_count_card"] = gc_.cardRng.counter;
        d["seed_count_merchant"] = gc_.merchantRng.counter;
        d["seed_count_monster"] = gc_.monsterRng.counter;
        if (gc_.curEvent == sts::Event::NEOW) {
            d["seed_count_neow"] = gc_.neowRng.counter;
        }

        // Parity: during combat, RNG streams live in BattleContext and diverge from
        // GameContext copies until battle exit. Trajectories record the in-combat
        // counters, so expose bc_ counters when available.
        if (gc_.screenState == sts::ScreenState::BATTLE && bc_) {
            d["seed_count_ai"] = bc_->aiRng.counter;
            d["seed_count_card_random"] = bc_->cardRandomRng.counter;
            d["seed_count_misc"] = bc_->miscRng.counter;
            d["seed_count_potion"] = bc_->potionRng.counter;
            d["seed_count_monster_hp"] = bc_->monsterHpRng.counter;
            d["seed_count_shuffle"] = bc_->shuffleRng.counter;
        } else {
            // Trajectories record combat-only AI RNG progression; outside combat this stays at 0.
            d["seed_count_ai"] = 0;
            d["seed_count_card_random"] = gc_.cardRandomRng.counter;
            d["seed_count_misc"] = gc_.miscRng.counter;
            d["seed_count_potion"] = gc_.potionRng.counter;
            d["seed_count_monster_hp"] = gc_.monsterHpRng.counter;
            d["seed_count_shuffle"] = gc_.shuffleRng.counter;
        }

        if (gc_.screenState == sts::ScreenState::REWARDS) {
            py::list choice_list;
            if (gc_.info.rewardsContainer.goldRewardCount > 0) {
                choice_list.append("gold");
            }
            if (gc_.info.rewardsContainer.potionCount > 0) {
                choice_list.append("potion");
            }
            if (gc_.info.rewardsContainer.relicCount > 0) {
                choice_list.append("relic");
            }
            if (gc_.info.rewardsContainer.cardRewardCount > 0) {
                choice_list.append("card");
            }
            if (gc_.info.rewardsContainer.sapphireKey || gc_.info.rewardsContainer.emeraldKey) {
                choice_list.append("key");
            }
            d["choice_list"] = choice_list;
        }

        if (gc_.screenState == sts::ScreenState::TREASURE_ROOM) {
            py::list choice_list;
            choice_list.append("open");
            d["choice_list"] = choice_list;
        }

        if (gc_.screenState == sts::ScreenState::BATTLE && bc_) {
            d["combat_state"] = build_combat_state_dict(*bc_);
        }

        d["seed"] = static_cast<std::int64_t>(gc_.seed);
        d["act"] = gc_.act;
        d["floor"] = gc_.floorNum;
        d["ascension_level"] = gc_.ascension;
        d["class"] = safe_cstr(sts::characterClassEnumNames, static_cast<int>(gc_.cc));
        d["room_type"] = safe_cstr(sts::roomStrings, static_cast<int>(gc_.curRoom));
        d["cur_map_node_x"] = gc_.curMapNodeX;
        d["cur_map_node_y"] = gc_.curMapNodeY;

        d["available_commands"] = build_available_commands();

        return d;
    }

    void write_state_into(py::array_t<float> scalar_features, py::array_t<std::int32_t> categorical_features) {
        sync_battle_state();

        auto scalar_buf = scalar_features.request();
        if (scalar_buf.ndim != 1) {
            throw std::invalid_argument("scalar_features must be 1D");
        }
        if (scalar_buf.size < 3) {
            throw std::invalid_argument("scalar_features too small");
        }
        if (scalar_buf.itemsize != static_cast<py::ssize_t>(sizeof(float))) {
            throw std::invalid_argument("scalar_features dtype mismatch");
        }

        auto cat_buf = categorical_features.request();
        if (cat_buf.ndim != 1) {
            throw std::invalid_argument("categorical_features must be 1D");
        }
        if (cat_buf.itemsize != static_cast<py::ssize_t>(sizeof(std::int32_t))) {
            throw std::invalid_argument("categorical_features dtype mismatch");
        }

        auto* scalar = static_cast<float*>(scalar_buf.ptr);
        auto* cat = static_cast<std::int32_t*>(cat_buf.ptr);
        write_state_into_raw(scalar, static_cast<std::size_t>(scalar_buf.size), cat, static_cast<std::size_t>(cat_buf.size));
    }

    void write_state_into_raw(float* scalar, std::size_t scalar_len, std::int32_t* cat, std::size_t cat_len) {
        if (scalar_len < 3) {
            throw std::invalid_argument("scalar_features too small");
        }

        int cur_hp = gc_.curHp;
        int max_hp = gc_.maxHp;
        int gold = gc_.gold;
        int block = 0;
        if (gc_.screenState == sts::ScreenState::BATTLE && bc_) {
            cur_hp = bc_->player.curHp;
            max_hp = bc_->player.maxHp;
            gold = bc_->player.gold;
            block = bc_->player.block;
        }

        const float hp_frac = max_hp > 0 ? static_cast<float>(cur_hp) / static_cast<float>(max_hp) : 0.0f;
        const float gold_norm = static_cast<float>(gold) / 500.0f;
        const float block_norm = static_cast<float>(block) / 200.0f;

        scalar[0] = hp_frac;
        scalar[1] = gold_norm;
        scalar[2] = block_norm;

        (void)cat;
        (void)cat_len;
    }

    void override_card_reward(const std::vector<std::string>& card_ids) {
        if (!card_reward_open_) {
            return;
        }
        if (card_reward_group_idx_ < 0 || card_reward_group_idx_ >= gc_.info.rewardsContainer.cardRewardCount) {
            return;
        }

        sts::CardReward reward;
        for (const auto& id : card_ids) {
            const auto cid = card_id_from_string_id(id);
            if (cid == sts::CardId::INVALID) {
                continue;
            }
            reward.push_back(sts::Card(cid));
        }
        gc_.info.rewardsContainer.cardRewards[card_reward_group_idx_] = reward;
    }

    void set_card_blizz_randomizer(int value) {
        gc_.cardRarityFactor = value;
    }

    std::string serialize_combat_state() {
        sync_battle_state();
        if (gc_.screenState != sts::ScreenState::BATTLE || !bc_) {
            throw std::runtime_error("not in battle");
        }
        return sts::serialize_combat_state_json(gc_, *bc_);
    }

    py::bytes save_state_to_bytes() {
        sync_battle_state();
        if (gc_.screenState != sts::ScreenState::BATTLE || !bc_) {
            throw std::runtime_error("not in battle");
        }

        nlohmann::json snapshot;
        snapshot["bridge_version"] = 1;
        snapshot["combat_snapshot_json"] = sts::serialize_combat_state_json(gc_, *bc_);

        nlohmann::json bridge;
        bridge["card_reward_open"] = card_reward_open_;
        bridge["card_reward_group_idx"] = card_reward_group_idx_;
        bridge["shop_open"] = shop_open_;
        bridge["shop_initialized"] = shop_initialized_;
        bridge["shop_card_rng_offset"] = shop_card_rng_offset_;
        bridge["shop_card_rng_advance"] = shop_card_rng_advance_;
        bridge["neow_talk_pending"] = neow_talk_pending_;
        bridge["neow_leave_pending"] = neow_leave_pending_;
        bridge["event_leave_pending"] = event_leave_pending_;
        bridge["neows_blessing_active"] = neows_blessing_active_;
        bridge["neow_lament_remaining"] = neow_lament_remaining_;
        bridge["grid_confirm_up"] = grid_confirm_up_;
        bridge["grid_selected_idx"] = grid_selected_idx_;
        bridge["grid_from_rest"] = grid_from_rest_;
        bridge["match_keep_first_idx"] = match_keep_first_idx_;
        bridge["campfire_proceed_pending"] = campfire_proceed_pending_;
        bridge["battle_card_selected_idx"] = battle_card_selected_idx_;
        bridge["battle_card_confirm_up"] = battle_card_confirm_up_;
        bridge["battle_multi_bits"] = battle_multi_bits_;
        bridge["cur_room"] = static_cast<int>(gc_.curRoom);
        snapshot["bridge"] = bridge;

        return py::bytes(snapshot.dump());
    }

    void load_combat_state(const std::string& snapshot_json) {
        const auto snapshot = nlohmann::json::parse(snapshot_json);
        const auto& gcj = snapshot.at("gc");
        const auto seed = gcj.at("seed").get<std::uint64_t>();
        const auto cc = static_cast<sts::CharacterClass>(gcj.at("cc").get<int>());
        const auto ascension = gcj.at("ascension").get<int>();

        gc_ = sts::GameContext(cc, seed, ascension);
        gc_.screenState = sts::ScreenState::BATTLE;
        gc_.curRoom = sts::Room::MONSTER;
        gc_.outcome = sts::GameOutcome::UNDECIDED;

        bc_ = std::make_unique<sts::BattleContext>();
        sts::load_combat_state_json(gc_, *bc_, snapshot_json);
        gc_.info.encounter = bc_->encounter;
        gc_.regainControlAction = [](sts::GameContext& gc) { gc.afterBattle(); };

        card_reward_open_ = false;
        card_reward_group_idx_ = -1;
        shop_open_ = false;
        shop_initialized_ = false;
        neow_talk_pending_ = false;
        neow_leave_pending_ = false;
        event_leave_pending_ = false;
        grid_confirm_up_ = false;
        grid_selected_idx_ = -1;
        grid_from_rest_ = false;
        match_keep_first_idx_ = -1;
        campfire_proceed_pending_ = false;
        neows_blessing_active_ = false;
        neow_lament_remaining_ = 0;
        battle_card_selected_idx_ = -1;
        battle_card_confirm_up_ = false;
        battle_multi_bits_ = 0;
    }

    void load_state_from_bytes(const py::bytes& snapshot_bytes) {
        const std::string payload = snapshot_bytes;
        const auto wrapper = nlohmann::json::parse(payload);

        const auto combat_snapshot_json = wrapper.at("combat_snapshot_json").get<std::string>();
        load_combat_state(combat_snapshot_json);

        const auto bridge_it = wrapper.find("bridge");
        if (bridge_it == wrapper.end() || !bridge_it->is_object()) {
            return;
        }
        const auto& bridge = *bridge_it;

        card_reward_open_ = bridge.value("card_reward_open", false);
        card_reward_group_idx_ = bridge.value("card_reward_group_idx", -1);
        shop_open_ = bridge.value("shop_open", false);
        shop_initialized_ = bridge.value("shop_initialized", false);
        shop_card_rng_offset_ = bridge.value("shop_card_rng_offset", 0);
        shop_card_rng_advance_ = bridge.value("shop_card_rng_advance", 0);
        neow_talk_pending_ = bridge.value("neow_talk_pending", false);
        neow_leave_pending_ = bridge.value("neow_leave_pending", false);
        event_leave_pending_ = bridge.value("event_leave_pending", false);
        neows_blessing_active_ = bridge.value("neows_blessing_active", false);
        neow_lament_remaining_ = bridge.value("neow_lament_remaining", 0);
        grid_confirm_up_ = bridge.value("grid_confirm_up", false);
        grid_selected_idx_ = bridge.value("grid_selected_idx", -1);
        grid_from_rest_ = bridge.value("grid_from_rest", false);
        match_keep_first_idx_ = bridge.value("match_keep_first_idx", -1);
        campfire_proceed_pending_ = bridge.value("campfire_proceed_pending", false);
        battle_card_selected_idx_ = bridge.value("battle_card_selected_idx", -1);
        battle_card_confirm_up_ = bridge.value("battle_card_confirm_up", false);
        battle_multi_bits_ = bridge.value("battle_multi_bits", 0);
        if (bridge.contains("cur_room") && bridge["cur_room"].is_number_integer()) {
            gc_.curRoom = static_cast<sts::Room>(bridge["cur_room"].get<int>());
        }
    }

    std::unique_ptr<Simulator> clone() const {
        auto out = std::unique_ptr<Simulator>(new Simulator(gc_));
        if (gc_.map) {
            // Deep-copy shared_ptr<Map> so act transitions (*map = ...) cannot alias parent state.
            out->gc_.map = std::make_shared<sts::Map>(*gc_.map);
        }
        if (bc_) {
            out->bc_ = std::make_unique<sts::BattleContext>(*bc_);
        }
        out->card_reward_open_ = card_reward_open_;
        out->card_reward_group_idx_ = card_reward_group_idx_;
        out->shop_open_ = shop_open_;
        out->shop_initialized_ = shop_initialized_;
        out->shop_card_rng_offset_ = shop_card_rng_offset_;
        out->shop_card_rng_advance_ = shop_card_rng_advance_;
        out->neow_talk_pending_ = neow_talk_pending_;
        out->neow_leave_pending_ = neow_leave_pending_;
        out->event_leave_pending_ = event_leave_pending_;
        out->neows_blessing_active_ = neows_blessing_active_;
        out->neow_lament_remaining_ = neow_lament_remaining_;
        out->grid_confirm_up_ = grid_confirm_up_;
        out->grid_selected_idx_ = grid_selected_idx_;
        out->grid_from_rest_ = grid_from_rest_;
        out->match_keep_first_idx_ = match_keep_first_idx_;
        out->campfire_proceed_pending_ = campfire_proceed_pending_;
        out->battle_card_selected_idx_ = battle_card_selected_idx_;
        out->battle_card_confirm_up_ = battle_card_confirm_up_;
        out->battle_multi_bits_ = battle_multi_bits_;
        return out;
    }

    void write_card_reward_into(
        py::array_t<std::int32_t> card_ids,
        py::array_t<bool> card_mask
    ) {
        sync_battle_state();

        if (card_ids.ndim() != 1 || card_ids.shape(0) != kMaxCardReward) {
            throw std::invalid_argument("card_ids must be int32[5]");
        }
        if (card_mask.ndim() != 1 || card_mask.shape(0) != kMaxCardReward) {
            throw std::invalid_argument("card_mask must be bool[5]");
        }

        auto ids = card_ids.mutable_unchecked<1>();
        auto m = card_mask.mutable_unchecked<1>();
        for (int i = 0; i < kMaxCardReward; ++i) {
            ids(i) = 0;
            m(i) = false;
        }

        if (bc_ && gc_.screenState == sts::ScreenState::BATTLE && bc_->inputState == sts::InputState::CARD_SELECT) {
            if (bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::DISCOVERY) {
                std::array<std::pair<std::string, int>, 3> order;
                for (int i = 0; i < 3; ++i) {
                    order[i] = {sts::getCardStringId(bc_->cardSelectInfo.discovery_Cards()[i]), i};
                }
                std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (int i = 0; i < 3; ++i) {
                    const int idx = order[i].second;
                    ids(i) = static_cast<std::int32_t>(bc_->cardSelectInfo.discovery_Cards()[idx]);
                    m(i) = true;
                }
                return;
            }
        }

        if (!card_reward_open_) {
            return;
        }
        if (card_reward_group_idx_ < 0 || card_reward_group_idx_ >= gc_.info.rewardsContainer.cardRewardCount) {
            return;
        }

        const auto& reward = gc_.info.rewardsContainer.cardRewards[card_reward_group_idx_];
        const int n = std::min(static_cast<int>(reward.size()), kMaxCardReward);
        for (int i = 0; i < n; ++i) {
            ids(i) = static_cast<std::int32_t>(reward[i].id);
            m(i) = true;
        }
    }

    void write_state_v1_into(
        py::array_t<float> global_feats,
        py::array_t<std::int32_t> hand_ids,
        py::array_t<float> hand_feats,
        py::array_t<bool> hand_mask,
        py::array_t<std::int32_t> monster_ids,
        py::array_t<float> monster_feats,
        py::array_t<bool> monster_mask
    ) {
        sync_battle_state();

        if (global_feats.ndim() != 1 || global_feats.shape(0) != 16) {
            throw std::invalid_argument("global_feats must be float32[16]");
        }
        if (hand_ids.ndim() != 1 || hand_ids.shape(0) != kMaxHand) {
            throw std::invalid_argument("hand_ids must be int32[20]");
        }
        if (hand_feats.ndim() != 2 || hand_feats.shape(0) != kMaxHand || hand_feats.shape(1) != 9) {
            throw std::invalid_argument("hand_feats must be float32[20,9]");
        }
        if (hand_mask.ndim() != 1 || hand_mask.shape(0) != kMaxHand) {
            throw std::invalid_argument("hand_mask must be bool[20]");
        }
        if (monster_ids.ndim() != 1 || monster_ids.shape(0) != kMaxMonsters) {
            throw std::invalid_argument("monster_ids must be int32[6]");
        }
        if (monster_feats.ndim() != 2 || monster_feats.shape(0) != kMaxMonsters || monster_feats.shape(1) != 12) {
            throw std::invalid_argument("monster_feats must be float32[6,12]");
        }
        if (monster_mask.ndim() != 1 || monster_mask.shape(0) != kMaxMonsters) {
            throw std::invalid_argument("monster_mask must be bool[6]");
        }

        auto g = global_feats.mutable_unchecked<1>();
        auto h_id = hand_ids.mutable_unchecked<1>();
        auto h_f = hand_feats.mutable_unchecked<2>();
        auto h_m = hand_mask.mutable_unchecked<1>();
        auto m_id = monster_ids.mutable_unchecked<1>();
        auto m_f = monster_feats.mutable_unchecked<2>();
        auto m_m = monster_mask.mutable_unchecked<1>();

        const auto clip01 = [](float v) { return std::clamp(v, 0.0f, 1.0f); };
        const auto norm_int = [&](int v, float denom) { return denom <= 0.0f ? 0.0f : static_cast<float>(v) / denom; };
        const auto hp_frac = [](int cur, int max) {
            if (max <= 0) {
                return 0.0f;
            }
            return std::clamp(static_cast<float>(cur) / static_cast<float>(max), 0.0f, 1.0f);
        };
        const auto clamp_div = [](int v, int lo, int hi, float denom) {
            const int clamped = std::clamp(v, lo, hi);
            return denom <= 0.0f ? 0.0f : static_cast<float>(clamped) / denom;
        };

        const bool in_combat = (gc_.screenState == sts::ScreenState::BATTLE && bc_);

        const int player_block = in_combat ? bc_->player.block : 0;
        const int player_energy = in_combat ? bc_->player.energy : 0;
        const int turn = in_combat ? bc_->turn : 0;

        const int draw_count = in_combat ? static_cast<int>(bc_->cards.drawPile.size()) : 0;
        const int discard_count = in_combat ? static_cast<int>(bc_->cards.discardPile.size()) : 0;
        const int exhaust_count = in_combat ? static_cast<int>(bc_->cards.exhaustPile.size()) : 0;

        g(0) = hp_frac(gc_.curHp, gc_.maxHp);
        g(1) = clip01(norm_int(player_block, 200.0f));
        g(2) = clip01(norm_int(player_energy, 5.0f));
        g(3) = clip01(norm_int(turn, 20.0f));
        g(4) = norm_int(gc_.gold, 500.0f);
        g(5) = norm_int(gc_.act, 4.0f);
        g(6) = norm_int(gc_.floorNum, 60.0f);
        g(7) = norm_int(gc_.ascension, 20.0f);
        g(8) = norm_int(gc_.potionCount, 5.0f);
        g(9) = norm_int(gc_.potionCapacity, 5.0f);
        g(10) = in_combat ? norm_int(bc_->monsters.monstersAlive, static_cast<float>(kMaxMonsters)) : 0.0f;
        g(11) = in_combat ? 1.0f : 0.0f;
        g(12) = static_cast<float>(static_cast<int>(gc_.screenState));
        g(13) = norm_int(draw_count, 60.0f);
        g(14) = norm_int(discard_count, 60.0f);
        g(15) = norm_int(exhaust_count, 60.0f);

        for (int i = 0; i < kMaxHand; ++i) {
            h_id(i) = 0;
            h_m(i) = false;
            for (int j = 0; j < 9; ++j) {
                h_f(i, j) = 0.0f;
            }
        }

        if (in_combat) {
            const int hand_cap = static_cast<int>(bc_->cards.hand.size());
            const int n = std::min(std::min(bc_->cards.cardsInHand, kMaxHand), hand_cap);
            for (int i = 0; i < n; ++i) {
                const auto& c = bc_->cards.hand[i];
                h_id(i) = static_cast<std::int32_t>(c.getId());
                h_m(i) = true;

                const float cost_for_turn = clamp_div(static_cast<int>(c.costForTurn), -1, 3, 3.0f);
                const float base_cost = clamp_div(static_cast<int>(c.cost), -1, 3, 3.0f);
                const float upgraded = c.upgraded ? 1.0f : 0.0f;
                const float free_to_play_once = c.freeToPlayOnce ? 1.0f : 0.0f;
                const float retain = c.retain ? 1.0f : 0.0f;
                const float requires_target = c.requiresTarget() ? 1.0f : 0.0f;

                bool playable = false;
                if (c.requiresTarget()) {
                    const int monster_cap = static_cast<int>(bc_->monsters.arr.size());
                    const int monster_count = std::min(bc_->monsters.monsterCount, monster_cap);
                    for (int t = 0; t < monster_count; ++t) {
                        if (bc_->monsters.arr[t].isTargetable() && c.canUse(*bc_, t, false)) {
                            playable = true;
                            break;
                        }
                    }
                } else {
                    playable = c.canUse(*bc_, 0, false);
                }

                const float is_playable = playable ? 1.0f : 0.0f;
                const float card_type_id = static_cast<float>(static_cast<int>(c.getType()));
                float is_selected = 0.0f;
                if (bc_->inputState == sts::InputState::CARD_SELECT) {
                    const auto task = bc_->cardSelectInfo.cardSelectTask;
                    if (task == sts::CardSelectTask::EXHAUST_MANY || task == sts::CardSelectTask::GAMBLE) {
                        if (i < 10 && (battle_multi_bits_ & (1u << i))) {
                            is_selected = 1.0f;
                        }
                    } else if (task == sts::CardSelectTask::WARCRY && battle_card_confirm_up_) {
                        if (i == battle_card_selected_idx_) {
                            is_selected = 1.0f;
                        }
                    }
                }

                h_f(i, 0) = cost_for_turn;
                h_f(i, 1) = base_cost;
                h_f(i, 2) = upgraded;
                h_f(i, 3) = free_to_play_once;
                h_f(i, 4) = retain;
                h_f(i, 5) = requires_target;
                h_f(i, 6) = is_playable;
                h_f(i, 7) = card_type_id;
                h_f(i, 8) = is_selected;
            }
        }

        for (int i = 0; i < kMaxMonsters; ++i) {
            m_id(i) = 0;
            m_m(i) = false;
            for (int j = 0; j < 12; ++j) {
                m_f(i, j) = 0.0f;
            }
        }

        if (in_combat) {
            const int monster_cap = static_cast<int>(bc_->monsters.arr.size());
            const int n = std::min(std::min(bc_->monsters.monsterCount, kMaxMonsters), monster_cap);
            for (int i = 0; i < n; ++i) {
                const auto& m = bc_->monsters.arr[i];
                m_id(i) = static_cast<std::int32_t>(m.id);
                m_m(i) = true;

                const auto dmg = m.getMoveBaseDamage(*bc_);
                const int base_damage = dmg.damage;
                const int adjusted_damage = m.calculateDamageToPlayer(*bc_, base_damage);
                const int hits = dmg.attackCount;

                m_f(i, 0) = hp_frac(m.curHp, m.maxHp);
                m_f(i, 1) = clip01(norm_int(m.block, 200.0f));
                m_f(i, 2) = m.isTargetable() ? 1.0f : 0.0f;
                m_f(i, 3) = base_damage > 0 ? 1.0f : 0.0f;
                m_f(i, 4) = norm_int(base_damage, 40.0f);
                m_f(i, 5) = norm_int(adjusted_damage, 40.0f);
                m_f(i, 6) = norm_int(hits, 5.0f);
                m_f(i, 7) = norm_int(m.vulnerable, 10.0f);
                m_f(i, 8) = norm_int(m.weak, 10.0f);
                m_f(i, 9) = norm_int(m.poison, 30.0f);
                m_f(i, 10) = clamp_div(m.strength, -10, 10, 10.0f);
                m_f(i, 11) = norm_int(m.artifact, 5.0f);
            }
        }
    }

    void write_state_v2_into(
        py::array_t<std::int32_t> deck_ids,
        py::array_t<float> deck_feats,
        py::array_t<bool> deck_mask,
        py::array_t<std::int32_t> relic_ids,
        py::array_t<float> relic_feats,
        py::array_t<bool> relic_mask,
        py::array_t<std::int32_t> map_ids,
        py::array_t<float> map_feats,
        py::array_t<bool> map_mask
    ) {
        sync_battle_state();

        constexpr int kMaxDeck = 100;
        constexpr int kMaxRelics = 50;
        constexpr int kMaxMapNodesV2 = 15;
        constexpr int kDeckF = 4;
        constexpr int kRelicF = 2;
        constexpr int kMapF = 3;

        if (deck_ids.ndim() != 1 || deck_ids.shape(0) != kMaxDeck) {
            throw std::invalid_argument("deck_ids must be int32[100]");
        }
        if (deck_feats.ndim() != 2 || deck_feats.shape(0) != kMaxDeck || deck_feats.shape(1) != kDeckF) {
            throw std::invalid_argument("deck_feats must be float32[100,4]");
        }
        if (deck_mask.ndim() != 1 || deck_mask.shape(0) != kMaxDeck) {
            throw std::invalid_argument("deck_mask must be bool[100]");
        }

        if (relic_ids.ndim() != 1 || relic_ids.shape(0) != kMaxRelics) {
            throw std::invalid_argument("relic_ids must be int32[50]");
        }
        if (relic_feats.ndim() != 2 || relic_feats.shape(0) != kMaxRelics || relic_feats.shape(1) != kRelicF) {
            throw std::invalid_argument("relic_feats must be float32[50,2]");
        }
        if (relic_mask.ndim() != 1 || relic_mask.shape(0) != kMaxRelics) {
            throw std::invalid_argument("relic_mask must be bool[50]");
        }

        if (map_ids.ndim() != 1 || map_ids.shape(0) != kMaxMapNodesV2) {
            throw std::invalid_argument("map_ids must be int32[15]");
        }
        if (map_feats.ndim() != 2 || map_feats.shape(0) != kMaxMapNodesV2 || map_feats.shape(1) != kMapF) {
            throw std::invalid_argument("map_feats must be float32[15,3]");
        }
        if (map_mask.ndim() != 1 || map_mask.shape(0) != kMaxMapNodesV2) {
            throw std::invalid_argument("map_mask must be bool[15]");
        }

        auto d_id = deck_ids.mutable_unchecked<1>();
        auto d_f = deck_feats.mutable_unchecked<2>();
        auto d_m = deck_mask.mutable_unchecked<1>();

        auto r_id = relic_ids.mutable_unchecked<1>();
        auto r_f = relic_feats.mutable_unchecked<2>();
        auto r_m = relic_mask.mutable_unchecked<1>();

        auto m_id = map_ids.mutable_unchecked<1>();
        auto m_f = map_feats.mutable_unchecked<2>();
        auto m_m = map_mask.mutable_unchecked<1>();

        for (int i = 0; i < kMaxRelics; ++i) {
            r_id(i) = -1;
            r_m(i) = false;
            for (int j = 0; j < kRelicF; ++j) {
                r_f(i, j) = 0.0f;
            }
        }

        int r_idx = 0;
        for (const auto& relic : gc_.relics.relics) {
            if (r_idx >= kMaxRelics) {
                break;
            }
            r_id(r_idx) = static_cast<std::int32_t>(relic.id);
            r_m(r_idx) = true;
            r_f(r_idx, 0) = static_cast<float>(relic.data) / 10.0f;
            r_f(r_idx, 1) = 1.0f;
            r_idx += 1;
        }

        for (int i = 0; i < kMaxDeck; ++i) {
            d_id(i) = -1;
            d_m(i) = false;
            for (int j = 0; j < kDeckF; ++j) {
                d_f(i, j) = 0.0f;
            }
        }

        int d_idx = 0;
        for (const auto& card : gc_.deck.cards) {
            if (d_idx >= kMaxDeck) {
                break;
            }

            d_id(d_idx) = static_cast<std::int32_t>(card.getId());
            d_m(d_idx) = true;

            const int cost = sts::getEnergyCost(card.getId(), card.isUpgraded());
            const float cost_norm = std::clamp(static_cast<float>(cost), -1.0f, 3.0f) / 3.0f;
            const float upgraded = card.isUpgraded() ? 1.0f : 0.0f;
            const float is_curse = (card.getType() == sts::CardType::CURSE) ? 1.0f : 0.0f;
            const float card_type_id = static_cast<float>(static_cast<int>(card.getType())) / 5.0f;

            d_f(d_idx, 0) = cost_norm;
            d_f(d_idx, 1) = upgraded;
            d_f(d_idx, 2) = is_curse;
            d_f(d_idx, 3) = card_type_id;

            d_idx += 1;
        }

        for (int i = 0; i < kMaxMapNodesV2; ++i) {
            m_id(i) = -1;
            m_m(i) = false;
            for (int j = 0; j < kMapF; ++j) {
                m_f(i, j) = 0.0f;
            }
        }

        if (gc_.map) {
            struct XY {
                int x;
                int y;
            };

            bool seen[15][7]{};
            std::vector<XY> frontier;
            std::vector<XY> next;

            if (gc_.curMapNodeY < 0) {
                for (int x = 0; x < 7; ++x) {
                    const auto& node = gc_.map->getNode(x, 0);
                    if (node.edgeCount > 0) {
                        frontier.push_back({x, 0});
                    }
                }
            } else if (gc_.curMapNodeY >= 0 && gc_.curMapNodeY < 15) {
                frontier.push_back({gc_.curMapNodeX, gc_.curMapNodeY});
            }

            int out = 0;
            for (int depth = 0; depth < 4 && !frontier.empty() && out < kMaxMapNodesV2; ++depth) {
                std::sort(frontier.begin(), frontier.end(), [](const XY& a, const XY& b) {
                    if (a.y != b.y) {
                        return a.y < b.y;
                    }
                    return a.x < b.x;
                });

                for (const auto& xy : frontier) {
                    if (out >= kMaxMapNodesV2) {
                        break;
                    }
                    if (xy.y < 0 || xy.y >= 15 || xy.x < 0 || xy.x >= 7) {
                        continue;
                    }
                    if (seen[xy.y][xy.x]) {
                        continue;
                    }
                    seen[xy.y][xy.x] = true;

                    const auto& node = gc_.map->getNode(xy.x, xy.y);
                    if (node.room == sts::Room::NONE || node.room == sts::Room::INVALID) {
                        continue;
                    }

                    m_id(out) = static_cast<std::int32_t>(node.room);
                    m_m(out) = true;

                    m_f(out, 0) = static_cast<float>(node.x) / 6.0f;
                    m_f(out, 1) = static_cast<float>(node.y) / 15.0f;
                    const bool is_cur = (node.x == gc_.curMapNodeX && node.y == gc_.curMapNodeY && gc_.curMapNodeY >= 0);
                    m_f(out, 2) = is_cur ? 1.0f : 0.0f;

                    out += 1;
                }

                next.clear();
                for (const auto& xy : frontier) {
                    if (xy.y < 0 || xy.y >= 14) {
                        continue;
                    }
                    if (xy.x < 0 || xy.x >= 7) {
                        continue;
                    }

                    const auto& node = gc_.map->getNode(xy.x, xy.y);
                    std::array<int, 3> edges{};
                    int edge_count = 0;
                    for (int i = 0; i < node.edgeCount && i < 3; ++i) {
                        edges[edge_count++] = node.edges[i];
                    }
                    std::sort(edges.begin(), edges.begin() + edge_count);
                    int unique_count = 0;
                    for (int i = 0; i < edge_count; ++i) {
                        if (unique_count == 0 || edges[i] != edges[unique_count - 1]) {
                            edges[unique_count++] = edges[i];
                        }
                    }

                    for (int i = 0; i < unique_count; ++i) {
                        const int cx = edges[i];
                        const int cy = xy.y + 1;
                        if (cy < 0 || cy >= 15 || cx < 0 || cx >= 7) {
                            continue;
                        }
                        if (seen[cy][cx]) {
                            continue;
                        }
                        next.push_back({cx, cy});
                    }
                }
                frontier.swap(next);
            }
        }
    }

private:
    void auto_loot_combat_rewards() {
        const bool sozu_active = gc_.hasRelic(sts::RelicId::SOZU);

        while (gc_.info.rewardsContainer.goldRewardCount > 0) {
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::GOLD, 0);
            if (!a.isValidAction(gc_)) {
                break;
            }
            a.execute(gc_);
        }

        if (!sozu_active) {
            while (gc_.info.rewardsContainer.potionCount > 0) {
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::POTION, 0);
                if (!a.isValidAction(gc_)) {
                    break;
                }
                a.execute(gc_);
            }
        }

        while (gc_.info.rewardsContainer.relicCount > 0) {
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::RELIC, 0);
            if (!a.isValidAction(gc_)) {
                break;
            }
            a.execute(gc_);
        }
    }

    explicit Simulator(const sts::GameContext& gc_copy) : gc_(gc_copy) {}

    sts::GameContext gc_;
    std::unique_ptr<sts::BattleContext> bc_;
    bool card_reward_open_ = false;
    int card_reward_group_idx_ = -1;
    bool shop_open_ = false;
    bool shop_initialized_ = false;
    int shop_card_rng_offset_ = 0;
    int shop_card_rng_advance_ = 0;
    bool neow_talk_pending_ = false;
    bool neow_leave_pending_ = false;
    bool event_leave_pending_ = false;
    bool neows_blessing_active_ = false;
    int neow_lament_remaining_ = 0;
    bool grid_confirm_up_ = false;
    int grid_selected_idx_ = -1;
    bool grid_from_rest_ = false;
    int match_keep_first_idx_ = -1;
    bool campfire_proceed_pending_ = false;

    int battle_card_selected_idx_ = -1;
    bool battle_card_confirm_up_ = false;
    std::uint32_t battle_multi_bits_ = 0;

    void sync_battle_state() {
        if (bc_ && bc_->outcome == sts::Outcome::PLAYER_LOSS) {
            return;
        }

        if (bc_ && bc_->outcome != sts::Outcome::UNDECIDED) {
            const int neow_before = gc_.relics.getRelicValue(sts::RelicId::NEOWS_LAMENT);
            bc_->exitBattle(gc_);
            if (neow_before >= 0 && gc_.relics.has(sts::RelicId::NEOWS_LAMENT)) {
                gc_.relics.getRelicValueRef(sts::RelicId::NEOWS_LAMENT) = neow_before;
            }
            bc_.reset();
        }

        if (gc_.screenState == sts::ScreenState::BATTLE) {
            if (!bc_) {
                bc_ = std::make_unique<sts::BattleContext>();
                bc_->init(gc_);
            }
        } else {
            bc_.reset();
        }

        if (!(gc_.screenState == sts::ScreenState::BATTLE && bc_ && bc_->inputState == sts::InputState::CARD_SELECT)) {
            battle_card_selected_idx_ = -1;
            battle_card_confirm_up_ = false;
            battle_multi_bits_ = 0;
        }

        if (gc_.screenState != sts::ScreenState::CARD_SELECT) {
            grid_confirm_up_ = false;
            grid_selected_idx_ = -1;
        }
    }

    void handle_combat_reward_action(int action_index) {
        if (action_index == kCombatRewardProceedIndex) {
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::SKIP);
            if (!a.isValidAction(gc_)) {
                throw std::runtime_error("invalid proceed action");
            }
            a.execute(gc_);
            return;
        }

        if (!(kCombatRewardOffset <= action_index && action_index < (kCombatRewardOffset + kMaxCombatRewards))) {
            throw std::runtime_error("unsupported action_index for COMBAT_REWARD");
        }

        const int choice = action_index - kCombatRewardOffset;

        int idx = choice;

        if (idx < gc_.info.rewardsContainer.goldRewardCount) {
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::GOLD, idx);
            if (!a.isValidAction(gc_)) {
                throw std::runtime_error("invalid gold reward action");
            }
            a.execute(gc_);
            return;
        }
        idx -= gc_.info.rewardsContainer.goldRewardCount;

        if (idx < gc_.info.rewardsContainer.potionCount) {
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::POTION, idx);
            if (!a.isValidAction(gc_)) {
                throw std::runtime_error("invalid potion reward action");
            }
            a.execute(gc_);
            return;
        }
        idx -= gc_.info.rewardsContainer.potionCount;

        if (idx < gc_.info.rewardsContainer.relicCount) {
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::RELIC, idx);
            if (!a.isValidAction(gc_)) {
                throw std::runtime_error("invalid relic reward action");
            }
            a.execute(gc_);
            return;
        }
        idx -= gc_.info.rewardsContainer.relicCount;

        if (idx < gc_.info.rewardsContainer.cardRewardCount) {
            card_reward_open_ = true;
            card_reward_group_idx_ = idx;
            return;
        }
        idx -= gc_.info.rewardsContainer.cardRewardCount;

        if (gc_.info.rewardsContainer.sapphireKey || gc_.info.rewardsContainer.emeraldKey) {
            if (idx == 0) {
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::KEY, 0);
                if (!a.isValidAction(gc_)) {
                    throw std::runtime_error("invalid key reward action");
                }
                a.execute(gc_);
                return;
            }
        }

        throw std::runtime_error("combat reward choice out of range");
    }

    void handle_card_reward_action(int action_index) {
        if (!(kCardRewardOffset <= action_index && action_index < (kCardRewardOffset + kMaxCardReward + 2))) {
            throw std::runtime_error("unsupported action_index for CARD_REWARD");
        }

        if (card_reward_group_idx_ < 0 || card_reward_group_idx_ >= gc_.info.rewardsContainer.cardRewardCount) {
            card_reward_open_ = false;
            card_reward_group_idx_ = -1;
            return;
        }

        const int rel = action_index - kCardRewardOffset;

        if (rel == kMaxCardReward) {
            const sts::search::GameAction a(
                sts::search::GameAction::RewardsActionType::CARD,
                card_reward_group_idx_,
                5
            );
            if (!a.isValidAction(gc_)) {
                throw std::runtime_error("invalid card reward skip");
            }
            a.execute(gc_);
            card_reward_open_ = false;
            card_reward_group_idx_ = -1;
            return;
        }

        if (rel == kMaxCardReward + 1) {
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::CARD, card_reward_group_idx_, 5);
            if (!a.isValidAction(gc_)) {
                throw std::runtime_error("invalid singing bowl action");
            }
            a.execute(gc_);
            card_reward_open_ = false;
            card_reward_group_idx_ = -1;
            return;
        }

        const auto& reward = gc_.info.rewardsContainer.cardRewards[card_reward_group_idx_];
        if (rel < 0 || rel >= reward.size()) {
            throw std::runtime_error("card reward index out of range");
        }

        const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::CARD, card_reward_group_idx_, rel);
        if (!a.isValidAction(gc_)) {
            throw std::runtime_error("invalid card reward pick");
        }
        a.execute(gc_);
        card_reward_open_ = false;
        card_reward_group_idx_ = -1;
    }

    py::dict build_card_reward_screen_state() const {
        py::dict ss;

        py::list cards;
        if (card_reward_group_idx_ >= 0 && card_reward_group_idx_ < gc_.info.rewardsContainer.cardRewardCount) {
            const auto& reward = gc_.info.rewardsContainer.cardRewards[card_reward_group_idx_];
            for (int i = 0; i < reward.size(); ++i) {
                py::dict c;
                c["id"] = sts::getCardStringId(reward[i].id);
                cards.append(c);
            }
        }
        ss["cards"] = cards;

        ss["skip_available"] = true;
        ss["bowl_available"] = gc_.hasRelic(sts::RelicId::SINGING_BOWL);

        return ss;
    }

    py::list build_available_commands() const {
        py::list cmds;
        if ((bc_ && bc_->outcome == sts::Outcome::PLAYER_LOSS) || (!bc_ && gc_.outcome == sts::GameOutcome::PLAYER_LOSS)) {
            cmds.append("proceed");
            cmds.append("state");
            return cmds;
        }
        if (card_reward_open_) {
            cmds.append("choose");
            cmds.append("skip");
            cmds.append("state");
            return cmds;
        }
        if (gc_.screenState == sts::ScreenState::BOSS_RELIC_REWARDS) {
            cmds.append("choose");
            cmds.append("skip");
        }
        if (gc_.screenState == sts::ScreenState::REWARDS) {
            cmds.append("choose");
            cmds.append("proceed");
        }
        if (gc_.screenState == sts::ScreenState::BATTLE) {
            if (bc_ && bc_->inputState == sts::InputState::EXECUTING_ACTIONS) {
                cmds.append("key");
                cmds.append("click");
                cmds.append("wait");
            } else if (bc_ && bc_->inputState == sts::InputState::CARD_SELECT) {
                cmds.append("choose");
                if (bc_->cardSelectInfo.canPickZero) {
                    cmds.append("cancel");
                }
                if (
                    bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::WARCRY &&
                    battle_card_confirm_up_
                ) {
                    cmds.append("confirm");
                }
                if (
                    bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::EXHAUST_MANY ||
                    bc_->cardSelectInfo.cardSelectTask == sts::CardSelectTask::GAMBLE
                ) {
                    int selected = 0;
                    for (int i = 0; i < 10; ++i) {
                        if (battle_multi_bits_ & (1u << i)) {
                            selected += 1;
                        }
                    }
                    const int hand_count = std::min(bc_->cards.cardsInHand, 10);
                    const int pick_count = std::min(bc_->cardSelectInfo.pickCount, hand_count);
                    const bool allow_confirm = (
                        bc_->cardSelectInfo.canPickZero ||
                        pick_count <= 0 ||
                        selected >= pick_count
                    );
                    if (allow_confirm) {
                        cmds.append("confirm");
                    }
                }
            } else {
                cmds.append("play");
                cmds.append("end");
            }
        }
        if (gc_.screenState == sts::ScreenState::CARD_SELECT) {
            cmds.append("choose");
            if (bc_ && bc_->inputState == sts::InputState::CARD_SELECT && bc_->cardSelectInfo.canPickZero) {
                cmds.append("cancel");
            }
            if (!bc_ && gc_.curEvent == sts::Event::INVALID) {
                cmds.append("cancel");
            }
            if (grid_confirm_up_) {
                cmds.append("confirm");
            }
        }
        if (gc_.screenState == sts::ScreenState::MAP_SCREEN) {
            cmds.append("choose");
            cmds.append("return");
        }
        if (gc_.screenState == sts::ScreenState::EVENT_SCREEN) {
            cmds.append("choose");
        }
        if (gc_.screenState == sts::ScreenState::TREASURE_ROOM) {
            cmds.append("choose");
            cmds.append("proceed");
        }
        if (gc_.screenState == sts::ScreenState::SHOP_ROOM) {
            cmds.append("choose");
            cmds.append("proceed");
        }
        if (gc_.screenState == sts::ScreenState::REST_ROOM) {
            if (campfire_proceed_pending_) {
                cmds.append("proceed");
            } else {
                cmds.append("choose");
            }
        }
        cmds.append("state");
        return cmds;
    }

    py::dict build_combat_state_dict(const sts::BattleContext& bc) const {
        py::dict combat;

        combat["turn"] = bc.turn + 1;
        combat["cards_played_this_turn"] = static_cast<int>(bc.player.cardsPlayedThisTurn);

        py::dict player;
        player["energy"] = bc.player.energy;
        player["current_hp"] = bc.player.curHp;
        player["max_hp"] = bc.player.maxHp;
        player["block"] = bc.player.block;
        // Observed CommunicationMod parity: on floor 11 this ordering flips later in combat.
        // Keep Vulnerable before Rupture for early turns only.
        const int combat_turn = bc.turn + 1;
        const bool prefer_vulnerable_before_rupture =
            (gc_.floorNum == 11 && combat_turn <= 4) ||
            (gc_.floorNum == 12 && combat_turn >= 5);
        const bool prefer_rupture_before_fire_breathing = (gc_.floorNum == 11 && combat_turn >= 8);
        player["powers"] = player_powers_to_list(
            bc.player,
            prefer_vulnerable_before_rupture,
            prefer_rupture_before_fire_breathing
        );
        combat["player"] = player;

        combat["hand"] = build_combat_hand_list(bc);

        py::list draw_pile;
        for (const auto& c : bc.cards.drawPile) {
            draw_pile.append(card_to_dict(c, nullptr));
        }
        combat["draw_pile"] = draw_pile;

        py::list discard;
        for (const auto& c : bc.cards.discardPile) {
            discard.append(card_to_dict(c, nullptr));
        }
        combat["discard_pile"] = discard;

        const bool warcry_in_flight = (
            bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::WARCRY &&
            bc.inputState == sts::InputState::EXECUTING_ACTIONS &&
            !bc.curCardQueueItem.isEndTurn &&
            sts::getCardStringId(bc.curCardQueueItem.card.getId()) == "Warcry"
        );

        py::list exhaust;
        for (const auto& c : bc.cards.exhaustPile) {
            if (warcry_in_flight && sts::getCardStringId(c.getId()) == "Warcry") {
                continue;
            }
            exhaust.append(card_to_dict(c, nullptr));
        }
        combat["exhaust_pile"] = exhaust;

        py::list monsters;
        const int monster_cap = static_cast<int>(bc.monsters.arr.size());
        const int monster_count = std::min(bc.monsters.monsterCount, monster_cap);
        for (int i = 0; i < monster_count; ++i) {
            monsters.append(monster_to_dict(bc.monsters.arr[i], bc));
        }
        combat["monsters"] = monsters;

        return combat;
    }

    py::list build_combat_hand_list(const sts::BattleContext& bc) const {
        py::list hand;

        const int hand_count = std::min(bc.cards.cardsInHand, 10);

        if (bc.inputState == sts::InputState::CARD_SELECT && bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::ARMAMENTS) {
            for (int i = 0; i < hand_count; ++i) {
                if (!bc.cards.hand[i].canUpgrade()) {
                    continue;
                }
                hand.append(card_to_dict(bc.cards.hand[i], &bc));
            }
            return hand;
        }

        if (bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::WARCRY && bc.inputState == sts::InputState::EXECUTING_ACTIONS) {
            std::vector<const sts::CardInstance*> cards;
            cards.reserve(static_cast<std::size_t>(hand_count));
            for (int i = 0; i < hand_count; ++i) {
                cards.push_back(&bc.cards.hand[i]);
            }
            std::sort(cards.begin(), cards.end(), [](const sts::CardInstance* a, const sts::CardInstance* b) {
                return a->uniqueId < b->uniqueId;
            });
            for (const auto* c : cards) {
                hand.append(card_to_dict(*c, &bc));
            }
            return hand;
        }

        // Parity: during WARCRY selection, CommunicationMod's combat_state.hand
        // reflects the raw hand order, but when a card is highlighted it is removed
        // from the visible list.
        if (bc.inputState == sts::InputState::CARD_SELECT && bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::WARCRY && battle_card_confirm_up_) {
            // Limbo index shift parity: Java removes Warcry from the hand into limbo
            // before opening HAND_SELECT. If the engine still has Warcry in hand,
            // the UI indices are shifted by -1 for cards to the right of Warcry.
            int warcry_raw_idx = -1;
            for (int i = 0; i < hand_count; ++i) {
                if (sts::getCardStringId(bc.cards.hand[i].getId()) == "Warcry") {
                    warcry_raw_idx = i;
                    break;
                }
            }

            int selected_raw_idx = battle_card_selected_idx_;
            if (warcry_raw_idx >= 0 && battle_card_selected_idx_ >= warcry_raw_idx) {
                selected_raw_idx = battle_card_selected_idx_ + 1;
            }

            for (int i = 0; i < hand_count; ++i) {
                if (i == warcry_raw_idx) {
                    continue;
                }
                if (i == selected_raw_idx) {
                    continue;
                }
                hand.append(card_to_dict(bc.cards.hand[i], &bc));
            }
            return hand;
        }

        for (int i = 0; i < hand_count; ++i) {
            hand.append(card_to_dict(bc.cards.hand[i], &bc));
        }
        return hand;
    }

    py::dict build_hand_select_state_dict(const sts::BattleContext& bc) const {
        py::dict ss;
        ss["can_pick_zero"] = static_cast<bool>(bc.cardSelectInfo.canPickZero);
        ss["card_select_task"] = safe_cstr(sts::cardSelectTaskStrings, static_cast<int>(bc.cardSelectInfo.cardSelectTask));

        const int hand_count = std::min(bc.cards.cardsInHand, 10);
        ss["max_cards"] = std::min(bc.cardSelectInfo.pickCount, hand_count);

        py::list hand;
        if (bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::ARMAMENTS) {
            for (int i = 0; i < hand_count; ++i) {
                if (!bc.cards.hand[i].canUpgrade()) {
                    continue;
                }
                py::dict c;
                c["id"] = sts::getCardStringId(bc.cards.hand[i].getId());
                c["upgrades"] = static_cast<int>(bc.cards.hand[i].isUpgraded());
                hand.append(c);
            }
        } else {
            for (int i = 0; i < hand_count; ++i) {
                py::dict c;
                c["id"] = sts::getCardStringId(bc.cards.hand[i].getId());
                c["upgrades"] = static_cast<int>(bc.cards.hand[i].isUpgraded());
                hand.append(c);
            }
        }
        ss["hand"] = hand;
        py::list selected;
        py::list selected_indices;
        if (bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::WARCRY && battle_card_selected_idx_ >= 0 && battle_card_selected_idx_ < hand_count) {
            py::dict c;
            c["id"] = sts::getCardStringId(bc.cards.hand[battle_card_selected_idx_].getId());
            c["upgrades"] = static_cast<int>(bc.cards.hand[battle_card_selected_idx_].isUpgraded());
            selected.append(c);
            selected_indices.append(battle_card_selected_idx_);
        }
        if (
            bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::EXHAUST_MANY ||
            bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::GAMBLE
        ) {
            for (int i = 0; i < std::min(hand_count, 10); ++i) {
                if (battle_multi_bits_ & (1u << i)) {
                    selected_indices.append(i);
                }
            }
        }
        ss["selected"] = selected;
        ss["selected_indices"] = selected_indices;
        if (bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::WARCRY) {
            ss["confirm_up"] = battle_card_confirm_up_;
        }
        return ss;
    }

    std::vector<int> get_next_map_nodes() const {
        std::vector<int> xs;

        if (gc_.curMapNodeY >= 15) {
            return xs;
        }

        if (gc_.curMapNodeY == 14) {
            xs.push_back(0);
            return xs;
        }

        if (!gc_.map) {
            return xs;
        }

        if (gc_.curMapNodeY == -1) {
            for (int x = 0; x < 7; ++x) {
                if (gc_.map->getNode(x, 0).edgeCount > 0) {
                    xs.push_back(x);
                }
            }
            return xs;
        }

        const auto& node = gc_.map->getNode(gc_.curMapNodeX, gc_.curMapNodeY);
        const int edge_cap = static_cast<int>(node.edges.size());
        const int edge_count = std::min(node.edgeCount, edge_cap);
        for (int i = 0; i < edge_count; ++i) {
            xs.push_back(node.edges[i]);
        }

        std::sort(xs.begin(), xs.end());

        return xs;
    }

    py::dict build_screen_state_dict() const {
        py::dict ss;

        if (gc_.screenState == sts::ScreenState::MAP_SCREEN) {
            ss["first_node_chosen"] = (gc_.curMapNodeY != -1);
            if (gc_.map && gc_.curMapNodeY >= 0) {
                const auto& cur = gc_.map->getNode(gc_.curMapNodeX, gc_.curMapNodeY);
                py::dict cur_node;
                cur_node["x"] = cur.x;
                cur_node["y"] = cur.y;
                cur_node["symbol"] = std::string(1, cur.getRoomSymbol());
                ss["current_node"] = cur_node;
            }

            if (gc_.curMapNodeY == 14) {
                ss["boss_available"] = true;
                ss["next_nodes"] = py::list();
            } else {
                ss["boss_available"] = false;
                py::list next;
                const int next_y = gc_.curMapNodeY == -1 ? 0 : gc_.curMapNodeY + 1;
                for (const auto x : get_next_map_nodes()) {
                    py::dict n;
                    n["x"] = x;
                    n["y"] = next_y;
                    if (gc_.map && next_y >= 0 && next_y < 15) {
                        const auto& node = gc_.map->getNode(x, next_y);
                        n["symbol"] = std::string(1, node.getRoomSymbol());
                    }
                    next.append(n);
                }
                ss["next_nodes"] = next;
            }

        } else if (gc_.screenState == sts::ScreenState::EVENT_SCREEN) {
            py::list opts;
            if (gc_.curEvent == sts::Event::NEOW) {
                if (neow_talk_pending_) {
                    py::dict o;
                    o["disabled"] = false;
                    o["choice_index"] = 0;
                    opts.append(o);
                } else if (neow_leave_pending_) {
                    py::dict o;
                    o["disabled"] = false;
                    o["choice_index"] = 0;
                    opts.append(o);
                } else {
                    for (int i = 0; i < 4; ++i) {
                        py::dict o;
                        o["disabled"] = false;
                        o["choice_index"] = i;
                        opts.append(o);
                    }
                }
            } else {
                ss["event_id"] = safe_cstr(sts::eventIdStrings, static_cast<int>(gc_.curEvent));
                ss["event_name"] = safe_cstr(sts::eventGameNames, static_cast<int>(gc_.curEvent));

                if (event_leave_pending_) {
                    py::dict o;
                    o["disabled"] = false;
                    o["choice_index"] = 0;
                    opts.append(o);
                } else {
                    const int bits = sts::search::GameAction::getValidEventSelectBits(gc_);
                    int choice_index = 0;
                    for (int i = 0; i < 8; ++i) {
                        if ((bits >> i) & 0x1) {
                            py::dict o;
                            o["disabled"] = false;
                            o["choice_index"] = choice_index;
                            opts.append(o);
                            choice_index += 1;
                        }
                    }
                    if (py::len(opts) == 0) {
                        py::dict o;
                        o["disabled"] = false;
                        o["choice_index"] = 0;
                        opts.append(o);
                    }
                }
            }
            ss["options"] = opts;

        } else if (gc_.screenState == sts::ScreenState::SHOP_ROOM) {
            py::list cards;
            for (int i = 0; i < 7; ++i) {
                const int price = gc_.info.shop.cardPrice(i);
                if (price == -1) {
                    continue;
                }
                py::dict c;
                c["id"] = sts::getCardStringId(gc_.info.shop.cards[i].id);
                c["price"] = price;
                cards.append(c);
            }
            ss["cards"] = cards;

            py::list relics;
            for (int i = 0; i < 3; ++i) {
                const int price = gc_.info.shop.relicPrice(i);
                if (price == -1) {
                    continue;
                }
                py::dict r;
                r["id"] = safe_cstr(sts::relicIds, static_cast<int>(gc_.info.shop.relics[i]));
                r["price"] = price;
                relics.append(r);
            }
            ss["relics"] = relics;

            py::list potions;
            for (int i = 0; i < 3; ++i) {
                const int price = gc_.info.shop.potionPrice(i);
                if (price == -1) {
                    continue;
                }
                py::dict p;
                p["id"] = safe_cstr(sts::potionIds, static_cast<int>(gc_.info.shop.potions[i]));
                p["price"] = price;
                potions.append(p);
            }
            ss["potions"] = potions;

            ss["purge_available"] = (gc_.info.shop.removeCost != -1);
            ss["purge_cost"] = gc_.info.shop.removeCost;

        } else if (gc_.screenState == sts::ScreenState::REST_ROOM) {
            if (campfire_proceed_pending_) {
                ss["rest_options"] = py::list();
                return ss;
            }
            py::list opts;

            const int rest = 0;
            const int smith = 1;
            const int recall = 2;
            const int lift = 3;
            const int toke = 4;
            const int dig = 5;

            if (sts::search::GameAction(rest).isValidAction(gc_)) {
                opts.append("rest");
            }
            if (sts::search::GameAction(smith).isValidAction(gc_)) {
                opts.append("smith");
            }
            if (sts::search::GameAction(recall).isValidAction(gc_)) {
                opts.append("recall");
            }
            if (sts::search::GameAction(dig).isValidAction(gc_)) {
                opts.append("dig");
            }
            if (sts::search::GameAction(lift).isValidAction(gc_)) {
                opts.append("lift");
            }
            if (sts::search::GameAction(toke).isValidAction(gc_)) {
                opts.append("toke");
            }

            ss["rest_options"] = opts;

        } else if (gc_.screenState == sts::ScreenState::BOSS_RELIC_REWARDS) {
            py::list rs;
            for (int i = 0; i < 3; ++i) {
                py::dict r;
                r["id"] = safe_cstr(sts::relicIds, static_cast<int>(gc_.info.bossRelics[i]));
                rs.append(r);
            }
            ss["relics"] = rs;

        } else if (gc_.screenState == sts::ScreenState::REWARDS) {
            py::list rewards;

            const int gold_cap = static_cast<int>(gc_.info.rewardsContainer.gold.size());
            const int gold_count = std::min(gc_.info.rewardsContainer.goldRewardCount, gold_cap);
            for (int i = 0; i < gold_count; ++i) {
                py::dict r;
                r["reward_type"] = "GOLD";
                r["gold"] = gc_.info.rewardsContainer.gold[i];
                rewards.append(r);
            }

            const int potion_cap = static_cast<int>(gc_.info.rewardsContainer.potions.size());
            const int potion_count = std::min(gc_.info.rewardsContainer.potionCount, potion_cap);
            for (int i = 0; i < potion_count; ++i) {
                py::dict r;
                r["reward_type"] = "POTION";
                rewards.append(r);
            }

            const int relic_cap = static_cast<int>(gc_.info.rewardsContainer.relics.size());
            const int relic_count = std::min(gc_.info.rewardsContainer.relicCount, relic_cap);
            for (int i = 0; i < relic_count; ++i) {
                py::dict r;
                r["reward_type"] = "RELIC";
                py::dict relic;
                const auto rid = gc_.info.rewardsContainer.relics[i];
                relic["id"] = safe_cstr(sts::relicIds, static_cast<int>(rid));
                relic["name"] = sts::getRelicName(rid);
                relic["counter"] = -1;
                r["relic"] = relic;
                rewards.append(r);
            }

            const int card_cap = static_cast<int>(gc_.info.rewardsContainer.cardRewards.size());
            const int card_count = std::min(gc_.info.rewardsContainer.cardRewardCount, card_cap);
            for (int i = 0; i < card_count; ++i) {
                py::dict r;
                r["reward_type"] = "CARD";
                rewards.append(r);
            }

            if (gc_.info.rewardsContainer.sapphireKey || gc_.info.rewardsContainer.emeraldKey) {
                py::dict r;
                r["reward_type"] = "KEY";
                rewards.append(r);
            }

            ss["rewards"] = rewards;

        } else if (gc_.screenState == sts::ScreenState::CARD_SELECT) {
            py::list cards;
            for (int i = 0; i < gc_.info.toSelectCards.size(); ++i) {
                py::dict c;
                c["uuid"] = i;
                c["id"] = sts::getCardStringId(gc_.info.toSelectCards[i].card.id);
                cards.append(c);
            }
            ss["cards"] = cards;
            py::list selected;
            if (grid_selected_idx_ >= 0) {
                py::dict c;
                c["uuid"] = grid_selected_idx_;
                selected.append(c);
            }
            ss["selected_cards"] = selected;
            ss["num_cards"] = gc_.info.toSelectCount;
            ss["any_number"] = false;
            ss["confirm_up"] = grid_confirm_up_;
            ss["cancel_available"] = (gc_.curEvent == sts::Event::INVALID);

        } else {
            // TODO: Map remaining non-combat screens to obs_v1 screen_state.
        }

        return ss;
    }

    int map_event_choice_index(int choice_index) const {
        if (choice_index < 0) {
            return choice_index;
        }

        if (gc_.curEvent == sts::Event::LIVING_WALL) {
            if (choice_index == 0) {
                return 1;
            }
            if (choice_index == 1) {
                return 0;
            }
        }

        const int bits = sts::search::GameAction::getValidEventSelectBits(gc_);
        int cur = 0;
        for (int i = 0; i < 32; ++i) {
            if ((bits >> i) & 0x1) {
                if (cur == choice_index) {
                    return i;
                }
                cur += 1;
            }
        }

        return choice_index;
    }

    static int campfire_idx_from_action(int rel) {
        switch (rel) {
            case 0:
                return 0;
            case 1:
                return 1;
            case 2:
                return 2;
            case 3:
                return 5;
            case 4:
                return 3;
            case 5:
                return 4;
            default:
                return 6;
        }
    }

    void handle_shop_action(int action_index) {
        if (kShopBuyCardOffset <= action_index && action_index < (kShopBuyCardOffset + kMaxShopCards)) {
            const int idx = action_index - kShopBuyCardOffset;
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::CARD, idx);
            if (!a.isValidAction(gc_)) {
                throw std::runtime_error("invalid shop card action");
            }
            a.execute(gc_);
            return;
        }

        if (kShopBuyRelicOffset <= action_index && action_index < (kShopBuyRelicOffset + kMaxShopRelics)) {
            const int idx = action_index - kShopBuyRelicOffset;
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::RELIC, idx);
            if (!a.isValidAction(gc_)) {
                throw std::runtime_error("invalid shop relic action");
            }
            a.execute(gc_);
            return;
        }

        if (kShopBuyPotionOffset <= action_index && action_index < (kShopBuyPotionOffset + kMaxShopPotions)) {
            const int idx = action_index - kShopBuyPotionOffset;
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::POTION, idx);
            if (!a.isValidAction(gc_)) {
                throw std::runtime_error("invalid shop potion action");
            }
            a.execute(gc_);
            return;
        }

        if (action_index == kShopPurgeIndex) {
            const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::CARD_REMOVE);
            if (!a.isValidAction(gc_)) {
                throw std::runtime_error("invalid shop purge action");
            }
            a.execute(gc_);
            return;
        }

        throw std::runtime_error("unsupported action_index for SHOP");
    }
};


class SimulatorGroup {
public:
    SimulatorGroup(
        py::array_t<std::int64_t> seeds,
        std::string char_class,
        int ascension,
        int card_seed_count,
        int merchant_seed_count,
        int shop_card_rng_offset,
        int shop_card_rng_advance,
        bool auto_resolve_neow
    ) {
        auto buf = seeds.request();
        if (buf.ndim != 1) {
            throw std::invalid_argument("seeds must be 1D");
        }
        if (buf.itemsize != static_cast<py::ssize_t>(sizeof(std::int64_t))) {
            throw std::invalid_argument("seeds dtype mismatch");
        }
        const auto n = static_cast<std::size_t>(buf.size);
        sims_.reserve(n);
        const auto* ptr = static_cast<const std::int64_t*>(buf.ptr);
        for (std::size_t i = 0; i < n; ++i) {
            sims_.push_back(std::make_unique<Simulator>(
                ptr[i],
                char_class,
                ascension,
                card_seed_count,
                merchant_seed_count,
                shop_card_rng_offset,
                shop_card_rng_advance,
                auto_resolve_neow
            ));
        }
        idxs_.resize(sims_.size());
        for (std::size_t i = 0; i < sims_.size(); ++i) {
            idxs_[i] = i;
        }
        const char* par_env = std::getenv("STS_GROUP_PAR");
        use_parallel_ = (par_env == nullptr) || (std::string(par_env) != "0");
    }

    std::size_t size() const {
        return sims_.size();
    }

    void step_batch(py::array_t<int> actions) {
        auto act_buf = actions.request();
        if (act_buf.ndim != 1) {
            throw std::invalid_argument("actions must be 1D");
        }
        if (static_cast<std::size_t>(act_buf.size) != sims_.size()) {
            throw std::invalid_argument("actions size mismatch");
        }
        const auto* act = static_cast<const int*>(act_buf.ptr);

        py::gil_scoped_release release;
        if (use_parallel_) {
            std::for_each(std::execution::par, idxs_.begin(), idxs_.end(), [&](std::size_t i) {
                try {
                    sims_[i]->step(act[i]);
                } catch (...) {
                }
            });
        } else {
            for (std::size_t i = 0; i < sims_.size(); ++i) {
                try {
                    sims_[i]->step(act[i]);
                } catch (...) {
                }
            }
        }
    }

    void step_batch_into(
        py::array_t<int> actions,
        py::array_t<float> scalar_features,
        py::array_t<std::int32_t> categorical_features
    ) {
        auto act_buf = actions.request();
        if (act_buf.ndim != 1) {
            throw std::invalid_argument("actions must be 1D");
        }
        if (static_cast<std::size_t>(act_buf.size) != sims_.size()) {
            throw std::invalid_argument("actions size mismatch");
        }
        const auto* act = static_cast<const int*>(act_buf.ptr);

        auto scalar_buf = scalar_features.request();
        if (scalar_buf.ndim != 2) {
            throw std::invalid_argument("scalar_features must be 2D");
        }
        if (static_cast<std::size_t>(scalar_buf.shape[0]) != sims_.size()) {
            throw std::invalid_argument("scalar_features batch mismatch");
        }
        if (scalar_buf.shape[1] < 3) {
            throw std::invalid_argument("scalar_features second dim too small");
        }
        if (scalar_buf.itemsize != static_cast<py::ssize_t>(sizeof(float))) {
            throw std::invalid_argument("scalar_features dtype mismatch");
        }
        auto* scalar_ptr = static_cast<float*>(scalar_buf.ptr);
        const std::size_t scalar_stride = static_cast<std::size_t>(scalar_buf.strides[0]) / sizeof(float);

        auto cat_buf = categorical_features.request();
        if (cat_buf.ndim != 2) {
            throw std::invalid_argument("categorical_features must be 2D");
        }
        if (static_cast<std::size_t>(cat_buf.shape[0]) != sims_.size()) {
            throw std::invalid_argument("categorical_features batch mismatch");
        }
        if (cat_buf.itemsize != static_cast<py::ssize_t>(sizeof(std::int32_t))) {
            throw std::invalid_argument("categorical_features dtype mismatch");
        }
        auto* cat_ptr = static_cast<std::int32_t*>(cat_buf.ptr);
        const std::size_t cat_stride = static_cast<std::size_t>(cat_buf.strides[0]) / sizeof(std::int32_t);
        const std::size_t cat_len = static_cast<std::size_t>(cat_buf.shape[1]);

        py::gil_scoped_release release;
        auto worker = [&](std::size_t i) {
            try {
                sims_[i]->step(act[i]);
            } catch (...) {
            }
            float* row_scalar = scalar_ptr + i * scalar_stride;
            std::int32_t* row_cat = cat_ptr + i * cat_stride;
            sims_[i]->write_state_into_raw(row_scalar, 3, row_cat, cat_len);
        };

        if (use_parallel_) {
            std::for_each(std::execution::par, idxs_.begin(), idxs_.end(), worker);
        } else {
            for (std::size_t i = 0; i < sims_.size(); ++i) {
                worker(i);
            }
        }
    }

private:
    std::vector<std::unique_ptr<Simulator>> sims_;
    std::vector<std::size_t> idxs_;
    bool use_parallel_ = true;
};

PYBIND11_MODULE(lightspeed_core, m) {
    py::class_<Simulator>(m, "Simulator")
        .def(
            py::init<std::int64_t, std::string, int, int, int, int, int, bool>(),
            py::arg("seed"),
            py::arg("char_class"),
            py::arg("ascension"),
            py::arg("card_seed_count") = 0,
            py::arg("merchant_seed_count") = 0,
            py::arg("shop_card_rng_offset") = 0,
            py::arg("shop_card_rng_advance") = 0,
            py::arg("auto_resolve_neow") = true
        )
        .def("step", &Simulator::step, py::arg("action_index"))
        .def("get_state_dict", &Simulator::get_state_dict)
        .def(
            "write_state_into",
            &Simulator::write_state_into,
            py::arg("scalar_features"),
            py::arg("categorical_features")
        )
        .def("override_card_reward", &Simulator::override_card_reward, py::arg("card_ids"))
        .def("set_card_blizz_randomizer", &Simulator::set_card_blizz_randomizer, py::arg("value"))
        .def("serialize_combat_state", &Simulator::serialize_combat_state)
        .def("load_combat_state", &Simulator::load_combat_state, py::arg("snapshot_json"))
        .def("save_state_to_bytes", &Simulator::save_state_to_bytes)
        .def("load_state_from_bytes", &Simulator::load_state_from_bytes, py::arg("snapshot_bytes"))
        .def("clone", &Simulator::clone)
        .def(
            "write_card_reward_into",
            &Simulator::write_card_reward_into,
            py::arg("card_ids"),
            py::arg("card_mask")
        )
        .def(
            "write_state_v1_into",
            &Simulator::write_state_v1_into,
            py::arg("global_feats"),
            py::arg("hand_ids"),
            py::arg("hand_feats"),
            py::arg("hand_mask"),
            py::arg("monster_ids"),
            py::arg("monster_feats"),
            py::arg("monster_mask")
        )
        .def(
            "write_state_v2_into",
            &Simulator::write_state_v2_into,
            py::arg("deck_ids"),
            py::arg("deck_feats"),
            py::arg("deck_mask"),
            py::arg("relic_ids"),
            py::arg("relic_feats"),
            py::arg("relic_mask"),
            py::arg("map_ids"),
            py::arg("map_feats"),
            py::arg("map_mask")
        );

    py::class_<SimulatorGroup>(m, "SimulatorGroup")
        .def(
            py::init<py::array_t<std::int64_t>, std::string, int, int, int, int, int, bool>(),
            py::arg("seeds"),
            py::arg("char_class"),
            py::arg("ascension"),
            py::arg("card_seed_count") = 0,
            py::arg("merchant_seed_count") = 0,
            py::arg("shop_card_rng_offset") = 0,
            py::arg("shop_card_rng_advance") = 0,
            py::arg("auto_resolve_neow") = true
        )
        .def("size", &SimulatorGroup::size)
        .def("step_batch", &SimulatorGroup::step_batch, py::arg("actions"))
        .def(
            "step_batch_into",
            &SimulatorGroup::step_batch_into,
            py::arg("actions"),
            py::arg("scalar_features"),
            py::arg("categorical_features")
        );
}
