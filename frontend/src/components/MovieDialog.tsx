import { useCallback, useEffect, useRef } from "react";
import { api, type Movie } from "../api";
import { useApp } from "../context";
import { useLoad } from "../hooks";
import { Poster } from "./Poster";
import { StarRating } from "./StarRating";

interface Props {
  movie: Movie;
  reason?: string;
  onClose: () => void;
}

export function MovieDialog({ movie, reason, onClose }: Props) {
  const { open, rate, ratingOf } = useApp();
  const dialog = useRef<HTMLDialogElement>(null);
  const load = useCallback((signal: AbortSignal) => api.details(movie.id, signal), [movie.id]);
  const { data, failed, retry } = useLoad(load);
  const details = data?.movie.id === movie.id ? data : null;

  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  useEffect(() => {
    dialog.current?.scrollTo(0, 0);
  }, [movie.id]);

  return (
    <dialog
      ref={dialog}
      className="dialog"
      aria-labelledby="dialog-title"
      onClose={onClose}
      onClick={(event) => event.target === dialog.current && dialog.current.close()}
    >
      <div className="dialog-body">
        <button className="dialog-close" onClick={() => dialog.current?.close()}>
          Close
        </button>
        <div className="dialog-main">
          <Poster movie={movie} />
          <div>
            <h2 id="dialog-title">{movie.title}</h2>
            <p className="facts">{facts(movie)}</p>
            {reason && <p className="reason">{reason}</p>}
            {details?.overview && <p className="overview">{details.overview}</p>}
            <div className="dialog-rate">
              <StarRating movie={movie} large />
              {ratingOf(movie) !== null && (
                <button className="link" onClick={() => rate(movie, null)}>
                  Remove rating
                </button>
              )}
            </div>
          </div>
        </div>
        {failed && (
          <p>
            Similar movies could not be loaded.{" "}
            <button className="link" onClick={retry}>
              Try again
            </button>
          </p>
        )}
        {details && details.similar.length > 0 && (
          <section>
            <h3>Rated alike by the same people</h3>
            <ul className="similar">
              {details.similar.map((similar) => (
                <li key={similar.id}>
                  <button className="card-open" onClick={() => open(similar)}>
                    <Poster movie={similar} />
                    <span className="card-title">{similar.title}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>
    </dialog>
  );
}

export function facts(movie: Movie): string {
  const average =
    movie.rating_average === null
      ? "No ratings yet"
      : `${movie.rating_average.toFixed(1)} out of 5 from ${movie.rating_count} ${
          movie.rating_count === 1 ? "rating" : "ratings"
        }`;
  return [movie.year, movie.genres.slice(0, 3).join(", "), average].filter(Boolean).join("  |  ");
}
