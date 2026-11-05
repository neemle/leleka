import { BadRequestException, PipeTransform } from '@nestjs/common';

/** The id in the path must be a positive integer; anything else is a 400 (an unknown but valid id is a 404 later). */
export class ParseIdPipe implements PipeTransform<string, number> {
  transform(value: string): number {
    if (!/^\d+$/.test(value)) throw new BadRequestException('id must be a positive integer');
    return Number(value);
  }
}

/** Case-insensitive substring match; an empty query matches everything. */
export function matches(text: string | null | undefined, q: string | undefined): boolean {
  if (!q) return true;
  return (text ?? '').toLowerCase().includes(q.toLowerCase());
}
