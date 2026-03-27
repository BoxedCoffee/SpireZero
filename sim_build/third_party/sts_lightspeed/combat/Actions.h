#ifndef STS_LIGHTSPEED_ACTIONS_H
#define STS_LIGHTSPEED_ACTIONS_H

#include <array>
#include <utility>
#include <functional>
#include <cstdint>
#include <vector>

#include "constants/PlayerStatusEffects.h"
#include "constants/MonsterStatusEffects.h"
#include "constants/Cards.h"
#include "constants/Potions.h"

#include "combat/InputState.h"
#include "combat/CardSelectInfo.h"

#include "combat/ActionQueue.h"

namespace sts {

    struct BattleContext;
    struct CardInstance;
    struct CardQueueItem;

    typedef std::array<std::uint16_t,5> DamageMatrix;

    struct Actions {
        static Action SetState(InputState state);

        template <PlayerStatus s> static Action BuffPlayer(int amount=1);
        template <PlayerStatus s> static Action DebuffPlayer(int amount=1, bool isSourceMonster=true);

        template <PlayerStatus s> static Action DecrementStatus(int amount=1);
        template <PlayerStatus s> static Action RemoveStatus();

        template <MonsterStatus> static Action BuffEnemy(int idx, int amount=1);
        template <MonsterStatus> static Action DebuffEnemy(int idx, int amount, bool isSourceMonster=true);
        template <MonsterStatus> static Action DebuffAllEnemy(int amount, bool isSourceMonster=true);

        static Action AttackEnemy(int idx, int damage);

        static Action AttackAllEnemy(int baseDamage);

        static Action AttackAllEnemy(DamageMatrix damageMatrix);

        static Action DamageEnemy(int idx, int damage);

        static Action DamageAllEnemy(int damage);

        static Action AttackPlayer(int idx, int damage);
        static Action DamagePlayer(int damage, bool selfDamage=false);

        static Action VampireAttack(int damage);

        static Action PlayerLoseHp(int hp, bool selfDamage=false);
        static Action HealPlayer(int amount);

        static Action MonsterGainBlock(int idx, int amount);
        static Action RollMove(int monsterIdx);
        static Action RollMoveWithTag(int monsterIdx, const char* tag);
        static Action ReactiveRollMove();

        static Action NoOpRollMove();

        static Action ChangeStance(Stance stance);
        static Action GainEnergy(int amount);
        static Action GainBlock(int amount);
        static Action DrawCards(int amount);

        static Action EmptyDeckShuffle();

        static Action ShuffleDrawPile();

        static Action ShuffleTempCardIntoDrawPile(CardId id, int count=1);

        static Action PlayTopCard(int monsterTargetIdx, bool exhausts);
        static Action MakeTempCardInHand(CardId card, bool upgraded= false, int amount = 1);
        static Action MakeTempCardInHand(CardInstance c, int amount = 1);
        static Action MakeTempCardInDrawPile(const CardInstance &c, int amount, bool shuffleInto);
        static Action MakeTempCardInDiscard(const CardInstance &c, int amount = 1);
        static Action MakeTempCardsInHand(std::vector<CardInstance> cards);

        static Action DiscardNoTriggerCard();

        static Action ClearCardQueue();
        static Action DiscardAtEndOfTurn();
        static Action DiscardAtEndOfTurnHelper();
        static Action RestoreRetainedCards(int count);

        static Action UnnamedEndOfTurnAction();
        static Action MonsterStartTurnAction();
        static Action TriggerEndOfTurnOrbsAction();

        static Action ExhaustTopCardInHand();
        static Action ExhaustSpecificCardInHand(int idx, std::int16_t uniqueId);

        static Action DamageRandomEnemy(int damage);
        static Action GainBlockRandomEnemy(int sourceMonster, int amount);

        static Action SummonGremlins();
        static Action SpawnTorchHeads();
        static Action SpireShieldDebuff();

        static Action ExhaustRandomCardInHand(int count);
        static Action MadnessAction();
        static Action RandomizeHandCost();
        static Action UpgradeRandomCardAction();

        static Action CodexAction();
        static Action ExhaustMany(int limit);
        static Action GambleAction();
        static Action ToolboxAction();
        static Action FiendFireAction(int targetIdx, int calculatedDamage);
        static Action SwordBoomerangAction(int baseDamage);

        static Action PutRandomCardsInDrawPile(CardType type, int count);
        static Action DiscoveryAction(CardType type, int amount);
        static Action InfernalBladeAction();
        static Action JackOfAllTradesAction(bool upgraded);
        static Action TransmutationAction(bool upgraded, int energy, bool useEnergy);
        static Action ViolenceAction(int count);

        static Action BetterDiscardPileToHandAction(int amount, CardSelectTask task);
        static Action ArmamentsAction();
        static Action DualWieldAction(int copyCount);
        static Action ExhumeAction();
        static Action ForethoughtAction(bool upgraded);
        static Action HeadbuttAction();
        static Action ChooseExhaustOne();
        static Action DrawToHandAction(CardSelectTask task, CardType cardType);
        static Action WarcryAction();

        static Action TimeEaterPlayCardQueueItem(const CardQueueItem &item);
        static Action UpgradeAllCardsInHand();
        static Action OnAfterCardUsed();
        static Action EssenceOfDarkness(int darkOrbsPerSlot);
        static Action IncreaseOrbSlots(int count);

        static Action SuicideAction(int monsterIdx, bool triggerRelics);

        static Action PoisonLoseHpAction();
        static Action RemovePlayerDebuffs();

        static Action DualityAction();

        static Action ApotheosisAction();
        static Action DropkickAction(int targetIdx);
        static Action EnlightenmentAction(bool upgraded);
        static Action EntrenchAction();
        static Action FeedAction(int idx, int damage, bool upgraded);
        static Action HandOfGreedAction(int idx, int damage, bool upgraded);
        static Action LimitBreakAction();
        static Action ReaperAction(int baseDamage);
        static Action RitualDaggerAction(int idx, int damage);
        static Action SecondWindAction(int blockPerCard);
        static Action SeverSoulExhaustAction();
        static Action SpotWeaknessAction(int target, int strength);
        static Action WhirlwindAction(int baseDamage, int energy, bool useEnergy);

        static Action AttackAllMonsterRecursive(DamageMatrix matrix, int timesRemaining);
    };

}

#endif //STS_LIGHTSPEED_ACTIONS_H
