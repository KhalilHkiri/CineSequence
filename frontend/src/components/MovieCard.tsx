import type { Movie } from "../api";
import { useApp } from "../context";
import { Poster } from "./Poster";
import { StarRating } from "./StarRating";

export function MovieCard({ movie, reason }: { movie: Movie; reason?: string }) {
  const { open } = useApp();
  return (
    <article className="card">
      <button className="card-open" onClick={() => open(movie)}>
        <Poster movie={movie} />
        <span className="card-title">{movie.title}</span>
        <span className="card-meta">{reason ?? movie.year ?? "Year unknown"}</span>
      </button>
      <StarRating movie={movie} />
    </article>
  );
}
