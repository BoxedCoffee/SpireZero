import com.megacrit.cardcrawl.random.Random;

public class _tmp_java_relic_roll {
  public static void main(String[] args) {
    long seed = Long.parseLong(args[0]);
    Random r = new Random(seed);
    for (int i = 0; i < 5; i++) {
      r.randomLong();
    }
    System.out.println(r.random(99));
  }
}
