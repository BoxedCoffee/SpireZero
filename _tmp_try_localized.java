import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.localization.LocalizedStrings;

public class _tmp_try_localized {
  public static void main(String[] args) throws Exception {
    Settings.language = Settings.GameLanguage.ENG;
    LocalizedStrings ls = new LocalizedStrings();
    CardCrawlGame.languagePack = ls;
    System.out.println("ok " + (CardCrawlGame.languagePack != null));
  }
}
