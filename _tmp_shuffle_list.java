import java.io.*;
import java.util.*;

public class _tmp_shuffle_list {
  public static void main(String[] args) throws Exception {
    long seed = Long.parseLong(args[0]);
    ArrayList<String> xs = new ArrayList<>();
    BufferedReader br = new BufferedReader(new InputStreamReader(System.in, "UTF-8"));
    String line;
    while ((line = br.readLine()) != null) {
      line = line.trim();
      if (line.isEmpty()) continue;
      xs.add(line);
    }
    Collections.shuffle(xs, new Random(seed));
    System.out.println(xs.get(0));
  }
}
