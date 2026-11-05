import { IsNotEmpty, IsOptional, IsString, ValidateIf } from 'class-validator';

export class CreateCompanyDto {
  @IsString()
  @IsNotEmpty()
  name!: string;

  @IsOptional()
  @IsString()
  website?: string | null;

  @IsOptional()
  @IsString()
  industry?: string | null;
}

export class UpdateCompanyDto {
  @ValidateIf((o: UpdateCompanyDto) => o.name !== undefined)
  @IsString()
  @IsNotEmpty()
  name?: string;

  @IsOptional()
  @IsString()
  website?: string | null;

  @IsOptional()
  @IsString()
  industry?: string | null;
}
