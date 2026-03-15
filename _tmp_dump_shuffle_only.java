import com.megacrit.cardcrawl.random.Random;
import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;

public class _tmp_dump_shuffle_only {
  private static ArrayList<String> readTier(String path, String tier) throws Exception {
    ArrayList<String> out = new ArrayList<>();
    try (BufferedReader br = new BufferedReader(new InputStreamReader(new FileInputStream(path), StandardCharsets.UTF_8))) {
      String line;
      boolean in = false;
      while ((line = br.readLine()) != null) {
        line = line.trim();
        if (line.isEmpty()) continue;
        if (line.startsWith(tier + " ")) {
          in = true;
          continue;
        }
        if (in && line.equals("---")) {
          break;
        }
        if (in) {
          out.add(line);
        }
      }
    }
    return out;
  }

  private static void dumpPrefix(String label, ArrayList<String> pool) {
    System.out.println(label + " size=" + pool.size());
    for (int i = 0; i < Math.min(10, pool.size()); i++) {
      System.out.println("  " + i + ":" + pool.get(i));
    }
  }

  public static void main(String[] args) throws Exception {
    long seed = Long.parseLong(args[0]);
    String poolsPath = args[1];

    ArrayList<String> common = readTier(poolsPath, "COMMON");
    ArrayList<String> uncommon = readTier(poolsPath, "UNCOMMON");
    ArrayList<String> rare = readTier(poolsPath, "RARE");

    Random relicRng = new Random(seed);
    Collections.shuffle(common, new java.util.Random(relicRng.randomLong()));
    Collections.shuffle(uncommon, new java.util.Random(relicRng.randomLong()));
    Collections.shuffle(rare, new java.util.Random(relicRng.randomLong()));

    dumpPrefix("COMMON", common);
    dumpPrefix("UNCOMMON", uncommon);
    dumpPrefix("RARE", rare);
  }
}
