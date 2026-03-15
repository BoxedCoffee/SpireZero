import com.megacrit.cardcrawl.random.Random;

public class _tmp_java_relic_roll_k {
  public static void main(String[] args) {
    long seed = Long.parseLong(args[0]);
    int k = Integer.parseInt(args[1]);
    Random r = new Random(seed);
    for (int i = 0; i < k; i++) {
      r.randomLong();
    }
    System.out.println(r.random(99));
  }
}
