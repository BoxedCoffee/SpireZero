import com.megacrit.cardcrawl.characters.AbstractPlayer.PlayerClass;
import com.megacrit.cardcrawl.helpers.RelicLibrary;
import com.megacrit.cardcrawl.random.Random;
import com.megacrit.cardcrawl.relics.AbstractRelic;
import java.util.ArrayList;
import java.util.Collections;

public class _tmp_dump_relic_pools_after_init {
  private static void dumpPrefix(String label, ArrayList<String> pool, int n) {
    System.out.println(label + " size=" + pool.size());
    for (int i = 0; i < Math.min(n, pool.size()); i++) {
      System.out.println("  " + i + ":" + pool.get(i));
    }
  }

  public static void main(String[] args) {
    long seed = Long.parseLong(args[0]);
    PlayerClass pc = PlayerClass.valueOf(args[1]);

    RelicLibrary.initialize();

    ArrayList<String> common = new ArrayList<>();
    ArrayList<String> uncommon = new ArrayList<>();
    ArrayList<String> rare = new ArrayList<>();
    ArrayList<String> shop = new ArrayList<>();
    ArrayList<String> boss = new ArrayList<>();

    RelicLibrary.populateRelicPool(common, AbstractRelic.RelicTier.COMMON, pc);
    RelicLibrary.populateRelicPool(uncommon, AbstractRelic.RelicTier.UNCOMMON, pc);
    RelicLibrary.populateRelicPool(rare, AbstractRelic.RelicTier.RARE, pc);
    RelicLibrary.populateRelicPool(shop, AbstractRelic.RelicTier.SHOP, pc);
    RelicLibrary.populateRelicPool(boss, AbstractRelic.RelicTier.BOSS, pc);

    Random relicRng = new Random(seed);

    Collections.shuffle(common, new java.util.Random(relicRng.randomLong()));
    Collections.shuffle(uncommon, new java.util.Random(relicRng.randomLong()));
    Collections.shuffle(rare, new java.util.Random(relicRng.randomLong()));
    Collections.shuffle(shop, new java.util.Random(relicRng.randomLong()));
    Collections.shuffle(boss, new java.util.Random(relicRng.randomLong()));

    dumpPrefix("COMMON", common, 10);
    dumpPrefix("UNCOMMON", uncommon, 10);
    dumpPrefix("RARE", rare, 10);
  }
}
