# Data

**Content note.** Comments include insults, ethnic slurs, personal references and discussions of politics.

Source: [WIA Nepal course programme](https://www.wianepal.org/). The project owner approved distribution of the masked data. The supplied CSV carries no separate dataset license notice. The MIT license covers the project code.

`data/nepali_sentiment.csv` has 4,006 comments in source order. The `text` column holds the comment and `label` holds comma-separated indices: 0 Negative, 1 Positive, 2 Neutral. Label counts overlap: Negative 1,969, Positive 2,371, Neutral 1,291. 1,448 comments have multiple labels.

I split by the label combination with seed 42: 2,804 train, 601 validation and 601 test. I retain row multiplicity when masking produces identical comments. Fresh training uses 3,030 vocabulary entries, including padding and unknown. The separate saved-checkpoint lookup retains original embedding indices only for cleaned words visible at least twice in the public training split. It excludes marker words and special entries. The loader maps every absent word to ID 1. The supplied filtered lookup and unchanged safetensors reproduce public checkpoint inference. Rebuilding the original index assignments from scratch requires the private training vocabulary.

Contact-number candidates are marked `[सम्पर्क]`. Person-name candidates are marked `[नाम]`. Whitespace around a masked span can change. The screen marked 6,804 word positions in 2,307 records. Four contact candidates were masked. Their ownership and purpose are unverified. I used local Nepali entity recognition, surnames and honorific patterns. Automatic screening can miss names or mask ordinary words. A second screen covered surname spellings in both scripts, titles, honorifics and contact patterns. It suppressed 46 whole comments, including every candidate from the residual review. An addendum review led to full masking of another 16 comments. These rounds retained row membership and cleaned token counts while removing some ordinary words. In a private comparison with the source, 1,696 of the released comments retained their complete original text. Released comments can still be linked to the source by comparing row order or matching verbatim text. The filtered hashes are a lookup format and allow testing visible words. Saved weights were originally trained on private inputs. Neither masking nor filtering guarantees anonymity.

Among the 601 public test comments, 1 has visible text and exactly matches a training comment, and 21 other test comments match training text made entirely of masking markers ([overlap counts](results/text-overlap.json)).

For a removal or correction, open a [GitHub issue](https://github.com/Prasha0x0/nepali-sentiment.prashansa.com.np/issues) with the record number, counting the first comment as 1. Supply only the record number in public. Request a private follow-up there if further details are necessary.
