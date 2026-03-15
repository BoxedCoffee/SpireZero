import com.megacrit.cardcrawl.helpers.CardLibrary;
import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.cards.AbstractCard.CardColor;
import com.megacrit.cardcrawl.cards.AbstractCard.CardRarity;
import com.megacrit.cardcrawl.cards.AbstractCard.CardType;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.localization.LocalizedStrings;
import java.util.ArrayList;

public class _tmp_dump_cardlibrary_pools {
  private static void dump(String label, ArrayList<AbstractCard> cards, CardColor color, CardRarity rarity, CardType type) {
    System.out.println(label);
    for (AbstractCard c : cards) {
      if (c.color != color) continue;
      if (c.rarity != rarity) continue;
      if (type != null && c.type != type) continue;
      System.out.println(c.cardID);
    }
    System.out.println("---");
  }

  public static void main(String[] args) throws Exception {
    Settings.language = Settings.GameLanguage.ENG;
    CardCrawlGame.languagePack = new LocalizedStrings();
    CardLibrary.initialize();

    ArrayList<AbstractCard> red = CardLibrary.getCardList(CardLibrary.LibraryType.RED);
    dump("RED_COMMON_ATTACK", red, CardColor.RED, CardRarity.COMMON, CardType.ATTACK);
    dump("RED_COMMON_SKILL", red, CardColor.RED, CardRarity.COMMON, CardType.SKILL);
    dump("RED_UNCOMMON_ATTACK", red, CardColor.RED, CardRarity.UNCOMMON, CardType.ATTACK);
    dump("RED_UNCOMMON_SKILL", red, CardColor.RED, CardRarity.UNCOMMON, CardType.SKILL);
    dump("RED_UNCOMMON_POWER", red, CardColor.RED, CardRarity.UNCOMMON, CardType.POWER);
    dump("RED_RARE_ATTACK", red, CardColor.RED, CardRarity.RARE, CardType.ATTACK);
    dump("RED_RARE_SKILL", red, CardColor.RED, CardRarity.RARE, CardType.SKILL);
    dump("RED_RARE_POWER", red, CardColor.RED, CardRarity.RARE, CardType.POWER);

    ArrayList<AbstractCard> colorless = CardLibrary.getCardList(CardLibrary.LibraryType.COLORLESS);
    dump("COLORLESS_UNCOMMON", colorless, CardColor.COLORLESS, CardRarity.UNCOMMON, null);
    dump("COLORLESS_RARE", colorless, CardColor.COLORLESS, CardRarity.RARE, null);
  }
}
