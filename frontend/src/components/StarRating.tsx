import { useId, useState } from "react";
import type { Movie } from "../api";
import { useApp } from "../context";

const STARS = [1, 2, 3, 4, 5];

export function StarRating({ movie, large = false }: { movie: Movie; large?: boolean }) {
  const { ratingOf, rate } = useApp();
  const [hovered, setHovered] = useState<number | null>(null);
  const name = useId();
  const rating = ratingOf(movie);
  const shown = hovered ?? rating ?? 0;

  return (
    <fieldset className={large ? "stars large" : "stars"} onMouseLeave={() => setHovered(null)}>
      <legend className="visually-hidden">Your rating for {movie.title}</legend>
      {STARS.map((star) => (
        <label
          key={star}
          className={star <= shown ? "on" : undefined}
          onMouseEnter={() => setHovered(star)}
        >
          <input
            type="radio"
            name={name}
            checked={rating === star}
            onChange={() => rate(movie, star)}
          />
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="m12 2.6 2.9 6 6.6.9-4.8 4.6 1.2 6.5L12 17.4l-5.9 3.2 1.2-6.5L2.5 9.5l6.6-.9z" />
          </svg>
          <span className="visually-hidden">{star === 1 ? "1 star" : `${star} stars`}</span>
        </label>
      ))}
    </fieldset>
  );
}
