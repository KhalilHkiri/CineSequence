import { useCallback, useMemo, useState } from "react";
import { api, type Movie, type Pick, type Recommendations } from "./api";
import { MovieCard } from "./components/MovieCard";
import { facts, MovieDialog } from "./components/MovieDialog";
import { MovieRow } from "./components/MovieRow";
import { Poster } from "./components/Poster";
import { StarRating } from "./components/StarRating";
import { AppContext, useApp } from "./context";
import {
  toRequest,
  useDebounced,
  useLoad,
  useRatings,
  useSharing,
  type RatedMovie,
} from "./hooks";
import tmdbLogo from "./tmdb.svg";

const LIKED_RATING = 4;
const NO_RECOMMENDATIONS: Recommendations = { picks: [], because_rows: [] };

function reasonFor(pick: Pick | undefined): string | undefined {
  if (!pick || pick.because.length === 0) return undefined;
  return `Because you liked ${pick.because.map((movie) => movie.title).join(" and ")}`;
}

export function App() {
  const { ratings, rate, clear } = useRatings();
  const [view, setView] = useState<"home" | "ratings">("home");
  const [query, setQuery] = useState("");
  const [opened, setOpened] = useState<Movie | null>(null);

  const home = useLoad(api.home);
  const loadRecommendations = useCallback(
    (signal: AbortSignal) =>
      ratings.length === 0
        ? Promise.resolve(NO_RECOMMENDATIONS)
        : api.recommend(toRequest(ratings), signal),
    [ratings],
  );
  const recommendations = useLoad(loadRecommendations);
  const picks = recommendations.data?.picks ?? [];

  const hasPosters = home.data?.has_posters ?? false;
  const canShare = home.data?.can_share ?? false;
  const sharing = useSharing(ratings, canShare);
  const context = useMemo(() => {
    const byId = new Map(ratings.map(({ movie, rating }) => [movie.id, rating]));
    return {
      hasPosters,
      ratingOf: (movie: Movie) => byId.get(movie.id) ?? null,
      rate,
      open: setOpened,
    };
  }, [ratings, rate, hasPosters]);

  const goTo = (next: "home" | "ratings") => {
    setView(next);
    setQuery("");
    window.scrollTo(0, 0);
  };

  let page;
  if (query.trim()) {
    page = <SearchPage query={query.trim()} />;
  } else if (view === "ratings") {
    page = (
      <>
        <RatingsPage ratings={ratings} onClear={clear} onBrowse={() => goTo("home")} />
        {canShare && <Sharing {...sharing} />}
      </>
    );
  } else if (home.failed) {
    page = (
      <Notice title="The movies could not be loaded" action="Try again" onAction={home.retry}>
        Check that the server is running.
      </Notice>
    );
  } else if (home.data) {
    page = (
      <>
        {picks[0] ? (
          <Hero pick={picks[0]} />
        ) : (
          <Welcome ratings={ratings} loading={recommendations.loading} />
        )}
        {recommendations.failed && (
          <p className="inline-error" role="alert">
            Your recommendations could not be updated.{" "}
            <button className="link" onClick={recommendations.retry}>
              Try again
            </button>
          </p>
        )}
        {picks.length > 1 && (
          <MovieRow
            title="Top picks for you"
            movies={picks.slice(1).map((pick) => pick.movie)}
            reasonFor={(movie) => {
              const strongest = picks.find((pick) => pick.movie.id === movie.id)?.because[0];
              return strongest && `Because you liked ${strongest.title}`;
            }}
          />
        )}
        {recommendations.data?.because_rows.map(({ liked, movies }) => (
          <MovieRow key={liked.id} title={`Because you liked ${liked.title}`} movies={movies} />
        ))}
        {home.data.rows.map((row) => (
          <MovieRow key={row.title} title={row.title} movies={row.movies} />
        ))}
      </>
    );
  } else {
    page = <p className="loading">Loading movies…</p>;
  }

  return (
    <AppContext value={context}>
      <header className="top">
        <button className="brand" onClick={() => goTo("home")}>
          CineSequence
        </button>
        <nav aria-label="Main">
          <button
            aria-current={view === "home" && !query ? "page" : undefined}
            onClick={() => goTo("home")}
          >
            Home
          </button>
          <button
            aria-current={view === "ratings" && !query ? "page" : undefined}
            onClick={() => goTo("ratings")}
          >
            My ratings{ratings.length > 0 && ` (${ratings.length})`}
          </button>
        </nav>
        <input
          type="search"
          className="search"
          aria-label="Search movies"
          placeholder="Search movies"
          maxLength={100}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
      </header>
      <main>{page}</main>
      <footer>
        <p>
          Recommendations by an item kNN model trained on{" "}
          <a href="https://grouplens.org/datasets/movielens/latest/">MovieLens</a>
          {canShare && " and ratings shared by visitors"}. Your ratings are kept in this browser
          {canShare && ", unless you choose to share them under My ratings"}.
        </p>
        {hasPosters && (
          <p className="credits">
            <img src={tmdbLogo} alt="TMDB" />
            This product uses the <a href="https://www.themoviedb.org">TMDB</a> API but is not
            endorsed or certified by TMDB.
          </p>
        )}
      </footer>
      {opened && (
        <MovieDialog
          movie={opened}
          reason={reasonFor(picks.find((pick) => pick.movie.id === opened.id))}
          onClose={() => setOpened(null)}
        />
      )}
    </AppContext>
  );
}

function Hero({ pick }: { pick: Pick }) {
  const { open } = useApp();
  const { movie } = pick;
  return (
    <section className="hero" aria-labelledby="hero-title">
      <div className="hero-text">
        <p className="hero-label">Your top pick</p>
        <h1 id="hero-title">{movie.title}</h1>
        <p className="facts">{facts(movie)}</p>
        <p className="reason">{reasonFor(pick)}</p>
        <div className="hero-actions">
          <button className="primary" onClick={() => open(movie)}>
            See details
          </button>
          <div className="hero-rate">
            <span>Seen it?</span>
            <StarRating movie={movie} large />
          </div>
        </div>
      </div>
      <Poster movie={movie} />
    </section>
  );
}

function Welcome({ ratings, loading }: { ratings: RatedMovie[]; loading: boolean }) {
  const hasLiked = ratings.some(({ rating }) => rating >= LIKED_RATING);
  let message = "Give 4 or 5 stars to movies you love. Your picks appear after the first one.";
  if (hasLiked && loading) message = "Finding movies for you…";
  else if (hasLiked) message = "We know too little about that movie. Rate another one you love.";
  else if (ratings.length > 0) message = "Now rate one you love, with 4 or 5 stars.";
  return (
    <section className="welcome">
      <h1>What do you love watching?</h1>
      <p role="status">{message}</p>
    </section>
  );
}

function SearchPage({ query }: { query: string }) {
  const settled = useDebounced(query, 200);
  const load = useCallback((signal: AbortSignal) => api.search(settled, signal), [settled]);
  const { data, failed, retry } = useLoad(load);
  if (failed) {
    return (
      <Notice title="The search did not work" action="Try again" onAction={retry}>
        Check that the server is running.
      </Notice>
    );
  }
  if (!data) return <p className="loading">Searching…</p>;
  if (data.length === 0) {
    return <Notice title={`No movies found for “${settled}”`}>Try fewer or shorter words.</Notice>;
  }
  return (
    <section className="page">
      <h1>Results for “{settled}”</h1>
      <Grid movies={data} />
    </section>
  );
}

interface RatingsPageProps {
  ratings: RatedMovie[];
  onClear: () => void;
  onBrowse: () => void;
}

function RatingsPage({ ratings, onClear, onBrowse }: RatingsPageProps) {
  if (ratings.length === 0) {
    return (
      <Notice title="You have not rated any movies" action="Browse movies" onAction={onBrowse}>
        Your ratings will appear here, and you can change them at any time.
      </Notice>
    );
  }
  const removeAll = () => {
    if (window.confirm("Remove all your ratings? This cannot be undone.")) onClear();
  };
  return (
    <section className="page">
      <div className="page-head">
        <h1>My ratings</h1>
        <button className="secondary" onClick={removeAll}>
          Remove all ratings
        </button>
      </div>
      <Grid movies={ratings.map(({ movie }) => movie)} />
    </section>
  );
}

function Sharing({ sharing, failed, toggle }: ReturnType<typeof useSharing>) {
  return (
    <section className="page sharing" aria-labelledby="sharing-title">
      <h2 id="sharing-title">Help improve the recommendations</h2>
      <label>
        <input type="checkbox" checked={sharing} onChange={() => void toggle()} />
        Share my ratings to train the model
      </label>
      <p>
        We then store your ratings with a random number, without your name or address. When you turn
        this off, we delete them. Models that were already trained keep what they learned until the
        next training.
      </p>
      {failed && <p role="alert">That did not work. Please try again.</p>}
    </section>
  );
}

function Grid({ movies }: { movies: Movie[] }) {
  return (
    <ul className="grid">
      {movies.map((movie) => (
        <li key={movie.id}>
          <MovieCard movie={movie} />
        </li>
      ))}
    </ul>
  );
}

interface NoticeProps {
  title: string;
  children: string;
  action?: string;
  onAction?: () => void;
}

function Notice({ title, children, action, onAction }: NoticeProps) {
  return (
    <section className="notice">
      <h1>{title}</h1>
      <p>{children}</p>
      {action && (
        <button className="primary" onClick={onAction}>
          {action}
        </button>
      )}
    </section>
  );
}
