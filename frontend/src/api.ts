export interface Movie {
  id: number;
  title: string;
  year: number | null;
  genres: string[];
  rating_average: number | null;
  rating_count: number;
}

export interface Home {
  rows: { title: string; movies: Movie[] }[];
  has_posters: boolean;
}

export interface MovieDetails {
  movie: Movie;
  overview: string | null;
  similar: Movie[];
}

export interface Pick {
  movie: Movie;
  because: Movie[];
}

export interface Recommendations {
  picks: Pick[];
  because_rows: { liked: Movie; movies: Movie[] }[];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, init);
  if (!response.ok) throw new Error(`Request to ${path} failed with status ${response.status}`);
  return response.json() as Promise<T>;
}

export const api = {
  home: (signal: AbortSignal) => request<Home>("/home", { signal }),
  details: (id: number, signal: AbortSignal) => request<MovieDetails>(`/movies/${id}`, { signal }),
  search: (query: string, signal: AbortSignal) =>
    request<Movie[]>(`/movies?q=${encodeURIComponent(query)}`, { signal }),
  recommend: (ratings: { movie_id: number; rating: number }[], signal: AbortSignal) =>
    request<Recommendations>("/recommendations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ratings }),
      signal,
    }),
};
