import com.megacrit.cardcrawl.helpers.CardLibrary;
import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.cards.AbstractCard.CardColor;
import com.megacrit.cardcrawl.cards.AbstractCard.CardRarity;
import java.util.ArrayList;

public class _tmp_dump_cardlibrary_red {
  public static void main(String[] args) throws Exception {
    CardLibrary.initialize();
    ArrayList<AbstractCard> red = CardLibrary.getCardList(CardLibrary.LibraryType.RED);
    int common=0, uncommon=0, rare=0, other=0;
    for (AbstractCard c : red) {
      if (c.color != CardColor.RED) continue;
      if (c.rarity == CardRarity.COMMON) common++;
      else if (c.rarity == CardRarity.UNCOMMON) uncommon++;
      else if (c.rarity == CardRarity.RARE) rare++;
      else other++;
    }
    System.out.println("red size="+red.size()+" common="+common+" uncommon="+uncommon+" rare="+rare+" other="+other);
    for (int i=0;i<Math.min(10, red.size());i++) {
      AbstractCard c=red.get(i);
      System.out.println(i+":"+c.cardID+" rarity="+c.rarity+" type="+c.type+" color="+c.color);
    }
  }
}
