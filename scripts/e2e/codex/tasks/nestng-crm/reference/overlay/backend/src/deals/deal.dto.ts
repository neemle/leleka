import { IsIn, IsInt, IsNotEmpty, IsNumber, IsOptional, IsString, Min, ValidateIf } from 'class-validator';
import { STAGES, Stage } from '../common/models';

export class CreateDealDto {
  @IsString()
  @IsNotEmpty()
  title!: string;

  @IsOptional()
  @IsNumber({ allowNaN: false, allowInfinity: false })
  @Min(0)
  amount?: number;

  @IsOptional()
  @IsIn(STAGES)
  stage?: Stage;

  @IsOptional()
  @IsInt()
  companyId?: number | null;

  @IsOptional()
  @IsInt()
  contactId?: number | null;
}

export class UpdateDealDto {
  @ValidateIf((o: UpdateDealDto) => o.title !== undefined)
  @IsString()
  @IsNotEmpty()
  title?: string;

  @IsOptional()
  @IsNumber({ allowNaN: false, allowInfinity: false })
  @Min(0)
  amount?: number;

  @IsOptional()
  @IsIn(STAGES)
  stage?: Stage;

  @IsOptional()
  @IsInt()
  companyId?: number | null;

  @IsOptional()
  @IsInt()
  contactId?: number | null;
}
