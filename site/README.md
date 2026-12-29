# Nepali sentiment site

Run the site from a checkout of the whole repository. The static build reads the public study and generates film states from the saved checkpoints and visible demonstration sentences.

Use Node 26 and install uv. From this directory run `npm ci`, `npx playwright install --with-deps chromium`, then `npm run verify`. Use `npm run dev` for the interactive site. After a change to the press or the saved study, run `npm run stills` before the final build.

The [data guide](../DATA.md) describes masking, the train and test split, checkpoint lookup and removal requests. [Public measurements](../results/study.json) and [archived results](../results/historical.json) use different inputs. The browser lab loads full-precision weights on request.
