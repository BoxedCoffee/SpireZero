import com.megacrit.cardcrawl.characters.AbstractPlayer.PlayerClass;
import com.megacrit.cardcrawl.helpers.RelicLibrary;
import com.megacrit.cardcrawl.relics.AbstractRelic;
import java.util.ArrayList;

public class _tmp_dump_relic_pool {
  public static void main(String[] args) {
    AbstractRelic.RelicTier tier = AbstractRelic.RelicTier.valueOf(args[0]);
    PlayerClass pc = PlayerClass.valueOf(args[1]);
    RelicLibrary.initialize();
    ArrayList<String> pool = new ArrayList<>();
    RelicLibrary.populateRelicPool(pool, tier, pc);
    System.out.println(pool.size());
    for (int i = 0; i < pool.size(); i++) {
      System.out.println(pool.get(i));
    }
  }
}
