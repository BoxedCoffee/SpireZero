import com.megacrit.cardcrawl.random.Random;

public class _tmp_sts_rng {
  public static void main(String[] args) {
    long seed = Long.parseLong(args[0]);
    int n = Integer.parseInt(args[1]);
    Random r = new Random(seed);
    for (int i = 0; i < n; i++) {
      System.out.println(r.randomLong());
    }
  }
}
