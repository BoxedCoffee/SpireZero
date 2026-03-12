#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

#include <combat/BattleContext.h>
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

constexpr int kEndTurnIndex = kUsePotionOffset + kUsePotionSize;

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

std::string screen_type_from_state(sts::ScreenState s) {
    switch (s) {
        case sts::ScreenState::BATTLE:
            return "COMBAT";
        case sts::ScreenState::MAP_SCREEN:
            return "MAP";
        case sts::ScreenState::EVENT_SCREEN:
            return "EVENT";
        case sts::ScreenState::REWARDS:
            return "COMBAT_REWARD";
        case sts::ScreenState::BOSS_RELIC_REWARDS:
            return "BOSS_REWARD";
        case sts::ScreenState::SHOP_ROOM:
            return "SHOP_SCREEN";
        case sts::ScreenState::REST_ROOM:
            return "REST";
        case sts::ScreenState::TREASURE_ROOM:
            return "TREASURE_ROOM";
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

py::dict card_to_dict(const sts::CardInstance& c, const sts::BattleContext* bc) {
    py::dict d;

    const auto id = c.getId();
    d["id"] = sts::getCardStringId(id);
    d["type"] = sts::cardTypeStrings[static_cast<int>(c.getType())];
    d["cost"] = static_cast<int>(c.costForTurn);
    d["has_target"] = static_cast<bool>(c.requiresTarget());

    if (bc != nullptr) {
        bool playable = false;
        if (c.requiresTarget()) {
            for (int target = 0; target < bc->monsters.monsterCount; ++target) {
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

py::dict monster_to_dict(const sts::Monster& m) {
    py::dict d;

    d["id"] = sts::monsterIdStrings[static_cast<int>(m.id)];
    d["current_hp"] = m.curHp;
    d["max_hp"] = m.maxHp;

    d["is_gone"] = m.isDeadOrEscaped();
    d["half_dead"] = m.isHalfDead();
    d["is_dead"] = !m.isAlive();

    return d;
}

py::list player_powers_to_list(const sts::Player& p) {
    py::list out;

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

        py::dict pd;
        pd["id"] = playerStatusStrings[i];
        pd["amount"] = amount;
        out.append(pd);
    }

    return out;
}

py::list relics_to_list(const sts::RelicContainer& rs) {
    py::list out;
    for (const auto& r : rs.relics) {
        py::dict d;
        d["id"] = sts::relicIds[static_cast<int>(r.id)];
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
    Simulator(std::int64_t seed, std::string char_class, int ascension)
        : gc_(parse_character_class(char_class), static_cast<std::uint64_t>(seed), ascension) {
        sync_battle_state();
    }

    void step(int action_index) {
        sync_battle_state();

        if (card_reward_open_) {
            handle_card_reward_action(action_index);
            sync_battle_state();
            return;
        }

        if (gc_.screenState == sts::ScreenState::BATTLE) {
            if (!bc_) {
                throw std::runtime_error("battle context not initialized");
            }

            const int rel_play = action_index - kPlayCardOffset;
            const int rel_potion = action_index - kUsePotionOffset;

            if (kPlayCardOffset <= action_index && action_index < (kPlayCardOffset + kPlayCardSize)) {
                const int hand_idx = rel_play / kNumTargets;
                const int target_slot = rel_play % kNumTargets;
                const int target_idx = target_slot == 0 ? 0 : target_slot - 1;

                const sts::search::Action a(sts::search::ActionType::CARD, hand_idx, target_idx);
                if (!a.isValidAction(*bc_)) {
                    throw std::runtime_error("invalid battle card action");
                }
                a.execute(*bc_);

            } else if (kUsePotionOffset <= action_index && action_index < (kUsePotionOffset + kUsePotionSize)) {
                const int pot_idx = rel_potion / kNumTargets;
                const int target_slot = rel_potion % kNumTargets;
                const int target_idx = target_slot == 0 ? -1 : target_slot - 1;

                const sts::search::Action a(sts::search::ActionType::POTION, pot_idx, target_idx);
                if (!a.isValidAction(*bc_)) {
                    throw std::runtime_error("invalid battle potion action");
                }
                a.execute(*bc_);

            } else if (action_index == kEndTurnIndex) {
                const sts::search::Action a(sts::search::ActionType::END_TURN);
                if (!a.isValidAction(*bc_)) {
                    throw std::runtime_error("invalid end turn action");
                }
                a.execute(*bc_);

            } else {
                throw std::runtime_error("unsupported action_index for COMBAT");
            }

        } else {
            if (action_index == kCombatRewardProceedIndex) {
                const sts::search::GameAction a(sts::search::GameAction::RewardsActionType::SKIP);
                if (!a.isValidAction(gc_)) {
                    throw std::runtime_error("invalid proceed action");
                }
                a.execute(gc_);
                sync_battle_state();
                return;
            }

            if (gc_.screenState == sts::ScreenState::MAP_SCREEN) {
                if (!(kMapOffset <= action_index && action_index < (kMapOffset + kMaxMapNodes))) {
                    throw std::runtime_error("unsupported action_index for MAP");
                }
                const int choose_idx = action_index - kMapOffset;
                const auto next_nodes = get_next_map_nodes();
                if (choose_idx < 0 || choose_idx >= static_cast<int>(next_nodes.size())) {
                    throw std::runtime_error("map choose index out of range");
                }
                const sts::search::GameAction a(next_nodes[choose_idx]);
                if (!a.isValidAction(gc_)) {
                    throw std::runtime_error("invalid map action");
                }
                a.execute(gc_);

            } else if (gc_.screenState == sts::ScreenState::EVENT_SCREEN) {
                if (!(kEventOffset <= action_index && action_index < (kEventOffset + kMaxEventOptions))) {
                    throw std::runtime_error("unsupported action_index for EVENT");
                }
                const int opt = action_index - kEventOffset;

        if (gc_.curEvent == sts::Event::NEOW) {
            if (opt == 0) {
                gc_.obtainRelic(sts::RelicId::NEOWS_LAMENT);
                gc_.screenState = sts::ScreenState::MAP_SCREEN;
                gc_.regainControlAction = nullptr;
                sync_battle_state();
                return;
            }
            if (opt == 1) {
                gc_.maxHp += static_cast<int>(static_cast<float>(gc_.maxHp) * 0.1f);
                gc_.screenState = sts::ScreenState::MAP_SCREEN;
                gc_.regainControlAction = nullptr;
                sync_battle_state();
                return;
            }
                }

        const int mapped_opt = map_event_choice_index(opt);
        const sts::search::GameAction a(mapped_opt);
        if (!a.isValidAction(gc_)) {
            throw std::runtime_error("invalid event action");
        }
        a.execute(gc_);

            } else if (gc_.screenState == sts::ScreenState::REST_ROOM) {
                if (!(kCampfireOffset <= action_index && action_index < (kCampfireOffset + 6))) {
                    throw std::runtime_error("unsupported action_index for REST");
                }
                const int rel = action_index - kCampfireOffset;
                const int mapped = campfire_idx_from_action(rel);
                const sts::search::GameAction a(mapped);
                if (!a.isValidAction(gc_)) {
                    throw std::runtime_error("invalid campfire action");
                }
                a.execute(gc_);

            } else if (gc_.screenState == sts::ScreenState::SHOP_ROOM) {
                handle_shop_action(action_index);

            } else if (gc_.screenState == sts::ScreenState::BOSS_RELIC_REWARDS) {
                if (kBossRelicOffset <= action_index && action_index < (kBossRelicOffset + kMaxBossRelics)) {
                    const sts::search::GameAction a(action_index - kBossRelicOffset);
                    if (!a.isValidAction(gc_)) {
                        throw std::runtime_error("invalid boss relic action");
                    }
                    a.execute(gc_);
                } else if (action_index == kBossRelicSkipIndex) {
                    const sts::search::GameAction a(3);
                    if (!a.isValidAction(gc_)) {
                        throw std::runtime_error("invalid boss relic skip action");
                    }
                    a.execute(gc_);
                } else {
                    throw std::runtime_error("unsupported action_index for BOSS_REWARD");
                }

            } else if (gc_.screenState == sts::ScreenState::REWARDS) {
                handle_combat_reward_action(action_index);

            } else if (gc_.screenState == sts::ScreenState::CARD_SELECT) {
                if (kGridSelectOffset <= action_index && action_index < (kGridSelectOffset + kMaxGridCards)) {
                    const int idx = action_index - kGridSelectOffset;
                    const sts::search::GameAction a(idx);
                    if (!a.isValidAction(gc_)) {
                        throw std::runtime_error("invalid grid select action");
                    }
                    a.execute(gc_);
                } else if (action_index == kGridConfirmIndex) {
                    return;
                } else {
                    throw std::runtime_error("unsupported action_index for GRID");
                }

            } else {
                throw std::runtime_error("unsupported screen_state for step");
            }
        }

        sync_battle_state();
    }

    py::dict get_state_dict() {
        sync_battle_state();

        py::dict d;
        if (card_reward_open_) {
            d["screen_type"] = "CARD_REWARD";
            d["screen_state"] = build_card_reward_screen_state();
        } else {
            d["screen_type"] = screen_type_from_state(gc_.screenState);
            d["screen_state"] = build_screen_state_dict();
        }

        d["gold"] = gc_.gold;
        d["relics"] = relics_to_list(gc_.relics);
        d["potions"] = potions_to_list(gc_);
        d["keys"] = keys_to_dict(gc_);

        if (gc_.screenState == sts::ScreenState::REWARDS) {
            py::list choice_list;
            if (gc_.info.rewardsContainer.goldRewardCount > 0) {
                choice_list.append("gold");
            }
            if (gc_.info.rewardsContainer.cardRewardCount > 0) {
                choice_list.append("card");
            }
            if (gc_.info.rewardsContainer.potionCount > 0) {
                choice_list.append("potion");
            }
            if (gc_.info.rewardsContainer.relicCount > 0) {
                choice_list.append("relic");
            }
            if (gc_.info.rewardsContainer.sapphireKey || gc_.info.rewardsContainer.emeraldKey) {
                choice_list.append("key");
            }
            d["choice_list"] = choice_list;
        }

        if (gc_.screenState == sts::ScreenState::BATTLE && bc_) {
            d["combat_state"] = build_combat_state_dict(*bc_);
        }

        d["available_commands"] = build_available_commands();

        return d;
    }

private:
    sts::GameContext gc_;
    std::unique_ptr<sts::BattleContext> bc_;
    bool card_reward_open_ = false;
    int card_reward_group_idx_ = -1;

    void sync_battle_state() {
        if (bc_ && bc_->outcome != sts::Outcome::UNDECIDED) {
            bc_->exitBattle(gc_);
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

        if (bc_ && bc_->outcome != sts::Outcome::UNDECIDED) {
            bc_->exitBattle(gc_);
            bc_.reset();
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
                cards.append(py::dict());
            }
        }
        ss["cards"] = cards;

        ss["skip_available"] = true;
        ss["bowl_available"] = gc_.hasRelic(sts::RelicId::SINGING_BOWL);

        return ss;
    }

    py::list build_available_commands() const {
        py::list cmds;
        if (gc_.screenState == sts::ScreenState::BOSS_RELIC_REWARDS) {
            cmds.append("skip");
        }
        if (gc_.screenState == sts::ScreenState::REWARDS) {
            cmds.append("proceed");
            cmds.append("confirm");
        }
        if (gc_.screenState == sts::ScreenState::BATTLE) {
            cmds.append("end");
        }
        return cmds;
    }

    py::dict build_combat_state_dict(const sts::BattleContext& bc) const {
        py::dict combat;

        combat["turn"] = bc.turn + 1;
        combat["cards_played_this_turn"] = static_cast<int>(bc.player.cardsPlayedThisTurn);

        py::dict player;
        player["energy"] = bc.player.energy;
        player["powers"] = player_powers_to_list(bc.player);
        combat["player"] = player;

        py::list hand;
        for (int i = 0; i < bc.cards.cardsInHand; ++i) {
            hand.append(card_to_dict(bc.cards.hand[i], &bc));
        }
        combat["hand"] = hand;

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

        py::list exhaust;
        for (const auto& c : bc.cards.exhaustPile) {
            exhaust.append(card_to_dict(c, nullptr));
        }
        combat["exhaust_pile"] = exhaust;

        py::list monsters;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            monsters.append(monster_to_dict(bc.monsters.arr[i]));
        }
        combat["monsters"] = monsters;

        return combat;
    }

    std::vector<int> get_next_map_nodes() const {
        std::vector<int> xs;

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
        for (int i = 0; i < node.edgeCount; ++i) {
            xs.push_back(node.edges[i]);
        }

        return xs;
    }

    py::dict build_screen_state_dict() const {
        py::dict ss;

        if (gc_.screenState == sts::ScreenState::MAP_SCREEN) {
            if (gc_.curMapNodeY == 14) {
                ss["boss_available"] = true;
                ss["next_nodes"] = py::list();
            } else {
                ss["boss_available"] = false;
                py::list next;
                for (const auto x : get_next_map_nodes()) {
                    py::dict n;
                    n["x"] = x;
                    n["y"] = gc_.curMapNodeY + 1;
                    next.append(n);
                }
                ss["next_nodes"] = next;
            }

        } else if (gc_.screenState == sts::ScreenState::EVENT_SCREEN) {
            py::list opts;
            if (gc_.curEvent == sts::Event::NEOW) {
                {
                    py::dict o;
                    o["disabled"] = false;
                    o["choice_index"] = 0;
                    opts.append(o);
                }
                {
                    py::dict o;
                    o["disabled"] = false;
                    o["choice_index"] = 1;
                    opts.append(o);
                }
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
                r["id"] = sts::relicIds[static_cast<int>(gc_.info.shop.relics[i])];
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
                p["id"] = sts::potionIds[static_cast<int>(gc_.info.shop.potions[i])];
                p["price"] = price;
                potions.append(p);
            }
            ss["potions"] = potions;

            ss["purge_available"] = (gc_.info.shop.removeCost != -1);
            ss["purge_cost"] = gc_.info.shop.removeCost;

        } else if (gc_.screenState == sts::ScreenState::REST_ROOM) {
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
                r["id"] = sts::relicIds[static_cast<int>(gc_.info.bossRelics[i])];
                rs.append(r);
            }
            ss["relics"] = rs;

        } else if (gc_.screenState == sts::ScreenState::REWARDS) {
            py::list rewards;

            for (int i = 0; i < gc_.info.rewardsContainer.goldRewardCount; ++i) {
                py::dict r;
                r["reward_type"] = "GOLD";
                rewards.append(r);
            }

            for (int i = 0; i < gc_.info.rewardsContainer.potionCount; ++i) {
                py::dict r;
                r["reward_type"] = "POTION";
                rewards.append(r);
            }

            for (int i = 0; i < gc_.info.rewardsContainer.relicCount; ++i) {
                py::dict r;
                r["reward_type"] = "RELIC";
                rewards.append(r);
            }

            for (int i = 0; i < gc_.info.rewardsContainer.cardRewardCount; ++i) {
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

            // TODO: Map reward claiming to the obs_v1 action space. sts_lightspeed's REWARDS state
            // uses GameAction to directly pick a card within a card reward, rather than presenting
            // a two-step reward-list -> card-select flow like CommunicationMod.

        } else if (gc_.screenState == sts::ScreenState::CARD_SELECT) {
            py::list cards;
            for (int i = 0; i < gc_.info.toSelectCards.size(); ++i) {
                py::dict c;
                c["uuid"] = i;
                c["id"] = sts::getCardStringId(gc_.info.toSelectCards[i].card.id);
                cards.append(c);
            }
            ss["cards"] = cards;
            ss["selected_cards"] = py::list();
            ss["num_cards"] = gc_.info.toSelectCount;
            ss["any_number"] = false;
            ss["confirm_up"] = false;

            // TODO: Properly map CARD_SELECT semantics (including multi-select + confirm) to obs_v1.

        } else {
            // TODO: Map remaining non-combat screens to obs_v1 screen_state.
        }

        return ss;
    }

    int map_event_choice_index(int choice_index) const {
        if (gc_.curEvent == sts::Event::NEOW) {
            return choice_index;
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

PYBIND11_MODULE(lightspeed_core, m) {
    py::class_<Simulator>(m, "Simulator")
        .def(py::init<std::int64_t, std::string, int>(), py::arg("seed"), py::arg("char_class"), py::arg("ascension"))
        .def("step", &Simulator::step, py::arg("action_index"))
        .def("get_state_dict", &Simulator::get_state_dict);
}
