# Free public deployment preparation

## Hosting and AI setup

The site is prepared for Cloudflare Pages Direct Upload on its Free plan. Static pages, the exported XGBoost model, and SHAP calculations run in the visitor's browser. An optional Pages Function calls the Gemini API only after a visitor presses **Get heart health guidance**. Cloudflare's free limits and Gemini quotas can change, so check the current plan and account limits before launch.

When the visitor requests guidance, the Gemini prompt contains the three strongest SHAP feature names and directions, plus the optional note they typed (up to 500 characters). It does not contain the entered measurements, name, roll number, full profile, or exact probability. The note is sent to Google Gemini for processing and is not stored or logged by this project. The page explains this before the user submits it. Google says free-tier prompts and responses may be used to improve its products; review Google's current terms before launch. Do not use this feature with real patient records or identifying information. The result is general education, not diagnosis or treatment advice.

The project is configured for `gemini-3.1-flash-lite`. Verify current model availability and free-tier terms in Google AI Studio before launch. Google does not guarantee a fixed daily request count for every account: exact Gemini limits are account- and model-specific and may change. Do not link billing or upgrade the Gemini project. When Gemini returns a quota/rate-limit error, the page shows clearly labeled fixed educational suggestions instead of presenting them as AI output. See Google's [model](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite), [pricing](https://ai.google.dev/gemini-api/docs/pricing), and [rate-limit](https://ai.google.dev/gemini-api/docs/rate-limits) documentation.

## Deploy later

1. Create or sign in to a free Cloudflare account and create a Pages Direct Upload project named `heart-disease-prediction-gdeepak`. Direct Upload is manual; it cannot later be converted to Git integration.
2. Create a Gemini API key in Google AI Studio and keep the project on the free tier with no billing account linked. Google currently says free-tier prompts and responses may be used to improve its products. Review this before enabling Gemini.
3. From this project folder, run `npx wrangler pages secret put GEMINI_API_KEY --project-name heart-disease-prediction-gdeepak`. Wrangler prompts for the secret; enter it directly into the terminal. Never put the key in JavaScript, HTML, a checked-in file, or chat. The key stays in Cloudflare's encrypted secret store and is not needed for model predictions.
4. Run `./check_deployment.sh` and resolve any reported issue.
5. Run `./deploy_cloudflare_pages.sh` from this folder. It uploads `static/` plus the `functions/` source for the Gemini endpoint. It does not upload datasets, notebooks, training artifacts, or the ZIP. Wrangler must be authenticated to the Cloudflare account and have network access.
6. Visit the resulting `https://heart-disease-prediction-gdeepak.pages.dev` address (if available) and verify local prediction, SHAP, AI advice, fallback behavior, the phone layout, and the browser console. If the Pages project name is already taken, change the project name consistently in `wrangler.jsonc`, the deployment script, and the URL.

The API key is used only by the server-side Pages Function and sent to Google in the `x-goog-api-key` request header. The Function does not log request bodies, and the project has no database or visitor profile storage. Rotating the key means replacing the Cloudflare secret. AI guidance also works without the key; the page then shows clearly labeled fixed educational suggestions.

## Public endpoint protection

The Gemini endpoint currently has request validation and a same-origin check, but no per-visitor rate limiter. The same-origin check is not bot protection: a public caller can still attempt to consume the Gemini project's free quota. Before enabling Gemini for an unrestricted public audience, configure a Cloudflare rate-limiting rule for `/api/health-advice` if the selected Pages hostname and account support it, then verify it with repeated requests. If that is not available, deploy with Gemini disabled until a suitable free abuse-control option is in place. Do not assume the secret key alone limits public requests.

## Limits and fallback

No hosted free API has unlimited guaranteed usage. Gemini can return a rate-limit error when the project's quota is reached or its capacity varies. This project then displays fixed educational guidance with an explicit label. It never switches to a paid model or turns on billing. The precise active limits are visible in Google AI Studio's Rate Limit dashboard.

Cloudflare Pages serves the static assets globally. The free `pages.dev` address is used, so no custom domain is required. Direct Upload is manual; each update is deployed by running the script again. Cloudflare says a Direct Upload project cannot later be converted to Git integration, so a separate project would be needed for automatic Git deployments. Current provider references: [Pages Direct Upload](https://developers.cloudflare.com/pages/get-started/direct-upload/), [Pages Functions bindings and secrets](https://developers.cloudflare.com/pages/functions/bindings/), and [Pages limits](https://developers.cloudflare.com/pages/platform/limits/).

## What gets published

The deployment includes website HTML/CSS/JavaScript, chart images, precomputed experiment summaries, the compact exported XGBoost model, and the small Pages Function source code. It excludes raw/clean CSVs, notebooks, Python training code, serialized joblib models, and the project ZIP. Since browser-side inference is public, the compact model and metrics are downloadable by visitors.

Before public launch, verify the Kaggle dataset's redistribution license; the source listing currently says its license is unknown. Keep the academic disclaimer visible. The model and generated ideas are not clinically validated and must not be used for diagnosis, treatment, or urgent-care decisions.
