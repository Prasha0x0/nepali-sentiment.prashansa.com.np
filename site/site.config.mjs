const slug = "nepali-sentiment";
const domain = slug + ".prashansa.com.np";
const repo = "https://github.com/Prasha0x0/" + domain;
const chapters = [
  [
    "line",
    0,
    "Sentence",
    "A sentence on a line",
    "I liked this food.",
    "Each word hangs from its headline, the shirorekha. An open frame marks a word outside the saved-checkpoint lookup.",
  ],
  [
    "memory",
    5,
    "Memory",
    "What survives a word?",
    "Follow the light from word to word.",
    "Each trace belongs to one hidden unit. Its height records the saved activation after a word. The two directions of the Bi-LSTM occupy separate bands. Its reverse pass has already seen the words ahead.",
  ],
  [
    "marks",
    13,
    "Decisions",
    "Where the marks fall",
    "Read each score against its own threshold.",
    "The models can select several labels. Each gauge holds four ink levels, one per model. The ticks are thresholds chosen on validation comments.",
  ],
  [
    "meeting",
    17,
    "Meeting",
    "A meeting in the morning",
    "The meeting is tomorrow morning at ten.",
    "Open frames mark the words that share the unknown token. A low threshold can admit a modest score.",
  ],
  [
    "rule",
    23,
    "Rule",
    "A rule without words",
    "Now compare macro F1 on the test set.",
    "A rule that always returns every label earns credit whenever a label is present. The pegs start at the all-label rule. Height shows the lead over the rule, enlarged.",
  ],
].map(([id, start, label, title, detail, reading]) => ({
  id: String(id),
  start: Number(start),
  label: String(label),
  title: String(title),
  detail: String(detail),
  reading: String(reading),
}));
export const routes = ["/", "/lab/", "/evidence/", "/paper/", "/about/"];
export default {
  name: "Nepali sentiment",
  slug,
  domain,
  worker: domain.replaceAll(".", "-"),
  repo,
  licence: "MIT",
  description:
    "Read a Nepali sentence word by word through four recurrent networks, then try your own sentence privately.",
  author: "Nepali sentiment study",
  links: {
    portfolio: "https://prashansa.com.np",
    hub: "https://wia.prashansa.com.np",
    repo,
    colab:
      "https://colab.research.google.com/github/Prasha0x0/" +
      domain +
      "/blob/main/notebooks/train.ipynb",
    data: repo + "/blob/main/DATA.md",
  },
  palette: {
    light: {
      paper: "#fbf2da",
      ink: "#201c19",
      muted: "#635745",
      line: "#91846a",
    },
    dark: {
      paper: "#201c19",
      ink: "#fbf2da",
      muted: "#cfbea5",
      line: "#908273",
    },
  },
  accent: { light: "#784700", dark: "#f8ae21" },
  classes: ["#c7796c", "#56ab96", "#9ea8cd"],
  fonts: {
    display: "Newsreader, Georgia, serif",
    body: "Manrope, system-ui, sans-serif",
  },
  pages: { story: true, lab: true, paper: true, about: true, evidence: true },
  film: {
    duration: 26,
    stills: {line:2, memory:8, marks:15, meeting:21, rule:24.5},
    chapters,
    poster: { wide: 2, tall: 2, og: 2, card: 8 },
    loop: { start: 5.7, length: 7 },
  },
};
